#include "SrConsumer.h"
#include <android/log.h>
#include <chrono>

#define TAG "SrConsumer"

// 【修改点 1】修改为你的模型文件名
// 确保 ecbsr_m10c32_360p.rknn 已经放入 assets 文件夹
#define MODEL_NAME "ecbsr_m10c32_360p.rknn"

// 定义核心数量 (RK3588/RK3576 有 3 个核心，可以用 2-3 个)
#define SR_CORE_NUM 2

SrConsumer::SrConsumer(ThreadSafeQueue<FramePacket>& queue, AAssetManager* asset_manager)
        : queue_(queue), asset_manager_(asset_manager) {
    // 初始化容器
    for (int i = 0; i < SR_CORE_NUM; ++i) {
        detectors_.push_back(std::unique_ptr<EsrganDetector>(new EsrganDetector()));
        futures_.push_back(std::future<int>());
        output_buffers_.push_back(std::vector<uint8_t>());
    }
}

// 静态线程任务函数 (保持不变)
int SrConsumer::thread_infer_task(EsrganDetector* det, std::vector<uint8_t> in_data,
                                  int w, int h, std::vector<uint8_t>& out_buffer, int core_id) {
    auto t_start = std::chrono::steady_clock::now();
    int ret = det->inference(in_data.data(), w, h, out_buffer);
    auto t_end = std::chrono::steady_clock::now();
    long cost_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();

    if (cost_ms > 100) {
        __android_log_print(ANDROID_LOG_WARN, TAG, "[Core %d] Inference took: %ld ms (SLOW!)", core_id, cost_ms);
    }
    return ret;
}

SrConsumer::~SrConsumer() {
    stop();
    if (window_) ANativeWindow_release(window_);
    if (sws_ctx_) sws_freeContext(sws_ctx_);
    if (rgba_buffer_) av_freep(&rgba_buffer_);
    if (rgba_frame_) av_frame_free(&rgba_frame_);
}

void SrConsumer::start() {
    if (is_running_) return;
    is_running_ = true;
    thread_ = std::thread(&SrConsumer::renderLoop, this);
}

void SrConsumer::stop() {
    if (!is_running_) return;
    is_running_ = false;
    if (thread_.joinable()) thread_.join();
}

void SrConsumer::setWindow(ANativeWindow* window) {
    if (window_) ANativeWindow_release(window_);
    window_ = window;
    if (window_) {
        ANativeWindow_acquire(window_);
        window_ready_ = true;
    } else {
        window_ready_ = false;
    }
}

void SrConsumer::renderLoop() {
    __android_log_print(ANDROID_LOG_INFO, TAG, "SR Render loop started (Model: %s).", MODEL_NAME);

    // --- 1. 初始化 Detectors ---
    bool all_ready = true;
    rknn_core_mask core_masks[3] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};

    for (int i = 0; i < SR_CORE_NUM; ++i) {
        // 自动分配核心，防止竞争
        rknn_core_mask mask = (i < 3) ? core_masks[i] : RKNN_NPU_CORE_AUTO;
        if (detectors_[i]->init(asset_manager_, MODEL_NAME, mask) != 0) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to init SR Detector %d", i);
            all_ready = false;
        }
    }

    if (!all_ready) return;

    long frame_count = 0;
    auto last_fps_time = std::chrono::steady_clock::now();

    while (is_running_) {
        FramePacket packet;
        if (!queue_.wait_and_pop(packet)) {
            if (is_running_) continue; else break;
        }
        AVFrame* src_frame = packet.frame;
        if (!src_frame) continue;

        // --- 2. 格式转换 (YUV -> RGBA) ---
        // 这里为了简单，我们保持 src_frame->width/height 不变。

        int process_w = src_frame->width;
        int process_h = src_frame->height;

        // --- 2. 格式转换 (YUV -> RGBA) ---
        // 使用 libswscale 将 YUV 数据转为 RGBA，方便 RGA 读取和录制
        if (!sws_ctx_ || input_width_ != process_w || input_height_ != process_h) {
            if (sws_ctx_) sws_freeContext(sws_ctx_);
            if (rgba_frame_) av_frame_free(&rgba_frame_);
            if (rgba_buffer_) av_freep(&rgba_buffer_);

            input_width_ = process_w;
            input_height_ = process_h;

            // SWS 只做颜色转换，不做缩放（最快）
            sws_ctx_ = sws_getContext(src_frame->width, src_frame->height, (AVPixelFormat)src_frame->format,
                                      input_width_, input_height_, AV_PIX_FMT_RGBA,
                                      SWS_BILINEAR, nullptr, nullptr, nullptr);

            rgba_frame_ = av_frame_alloc();
            int num_bytes = av_image_get_buffer_size(AV_PIX_FMT_RGBA, input_width_, input_height_, 1);
            rgba_buffer_ = (uint8_t*)av_malloc(num_bytes);
            av_image_fill_arrays(rgba_frame_->data, rgba_frame_->linesize, rgba_buffer_, AV_PIX_FMT_RGBA, input_width_, input_height_, 1);
        }

        sws_scale(sws_ctx_, (uint8_t const * const *)src_frame->data, src_frame->linesize, 0,
                  src_frame->height, rgba_frame_->data, rgba_frame_->linesize);

        // 深拷贝数据用于异步推理
        int data_size = input_width_ * input_height_ * 4;
        std::vector<uint8_t> current_input_data(rgba_frame_->data[0], rgba_frame_->data[0] + data_size);

        // 【新增】录制原始视频流 (Origin)
        // 我们在收到数据的第一刻就进行初始化和写入
        if (need_record_) {
            if (!recorder_origin_.isRecording()) {
                // 注意：这个路径需要App有写权限，建议用getExternalFilesDir的路径
                std::string path = "/data/video_origin.mp4";
                recorder_origin_.start(input_width_, input_height_, RECORD_FPS, path);
            }
            // 写入原始帧
            recorder_origin_.writeFrame(current_input_data.data());
        }

        // --- 3. 多核调度 (Harvest -> Submit) ---
        int target_idx = -1;

        // Harvest (收割完成的任务)
        for (int i = 0; i < SR_CORE_NUM; ++i) {
            if (futures_[i].valid() && futures_[i].wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                int ret = futures_[i].get();

                if (ret == 0 && window_ && window_ready_) {
                    auto& res_buf = output_buffers_[i];

                    // 【修改 2】获取模型实际输出尺寸
                    // 你的新模型输出应该是 1280x720
                    int out_w = detectors_[i]->getOutputWidth();
                    int out_h = detectors_[i]->getOutputHeight();

                    // 设置 NativeWindow 的缓冲区大小为超分后的尺寸
                    ANativeWindow_setBuffersGeometry(window_, out_w, out_h, WINDOW_FORMAT_RGBA_8888);

                    // 【修改点 3】根据模型实际输出设置窗口缓冲区
                    ANativeWindow_setBuffersGeometry(window_, out_w, out_h, WINDOW_FORMAT_RGBA_8888);

                    ANativeWindow_Buffer buffer;
                    if (ANativeWindow_lock(window_, &buffer, nullptr) == 0) {
                        uint8_t* dst = (uint8_t*)buffer.bits;
                        uint8_t* src = res_buf.data();

                        // 逐行拷贝 (处理 stride 对齐)
                        int line_bytes = out_w * 4; // RGBA
                        for (int h = 0; h < out_h; ++h) {
                            // src 已经是 RGBA 格式了 (由 EsrganDetector 处理好)
                            memcpy(dst + h * buffer.stride * 4, src + h * line_bytes, line_bytes);
                        }
                        ANativeWindow_unlockAndPost(window_);
                    }
                    frame_count++;


                    // 【新增】录制超分视频流 (SR)
                    if (need_record_) {
                        if (!recorder_sr_.isRecording()) {
                            std::string path = "/data/video_sr.mp4";
                            recorder_sr_.start(out_w, out_h, RECORD_FPS, path);
                        }
                        // 写入超分帧
                        recorder_sr_.writeFrame(res_buf.data());

                        // 计数与停止
                        recorded_frames_++;
                        if (recorded_frames_ >= TARGET_RECORD_FRAMES) {
                            need_record_ = false;
                            recorder_origin_.stop();
                            recorder_sr_.stop();
                            __android_log_print(ANDROID_LOG_INFO, TAG, "Recording finished (10s captured).");
                        }
                    }
                }
            }
        }

        // Find Idle Core & Submit
        for (int i = 0; i < SR_CORE_NUM; ++i) {
            int idx = (current_det_index_ + i) % SR_CORE_NUM;
            bool is_idle = !futures_[idx].valid() ||
                           (futures_[idx].wait_for(std::chrono::milliseconds(0)) == std::future_status::ready);

            if (is_idle) {
                target_idx = idx;
                break;
            }
        }

        if (target_idx != -1) {
            // 提交任务: 传入 RGBA 原图数据，Detector 内部会用 RGA 缩放到 256x256
            futures_[target_idx] = std::async(std::launch::async,
                                              thread_infer_task,
                                              detectors_[target_idx].get(),
                                              std::move(current_input_data),
                                              input_width_,
                                              input_height_,
                                              std::ref(output_buffers_[target_idx]),
                                              target_idx);

            current_det_index_ = (target_idx + 1) % SR_CORE_NUM;
        }

        // FPS 打印
        auto now = std::chrono::steady_clock::now();
        long elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_fps_time).count();
        if (elapsed >= 2000) {
            float fps = frame_count * 1000.0f / elapsed;
            __android_log_print(ANDROID_LOG_INFO, TAG, "Display FPS: %.2f", fps);
            frame_count = 0;
            last_fps_time = now;
        }

        av_frame_free(&src_frame);
    }

    // 退出循环时确保停止
    if (recorder_origin_.isRecording()) recorder_origin_.stop();
    if (recorder_sr_.isRecording()) recorder_sr_.stop();
}