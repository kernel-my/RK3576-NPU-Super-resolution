#include "NpuConsumer.h"
#include <android/log.h>
#include <chrono>

// 引入 OpenCV 头文件
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>

#define TAG "NpuConsumerSimple" // 使用新 TAG

// 这里的 MODEL_NAME 和 LABEL_NAME 必须与你 src/main/assets 目录下的文件名一致
static const char* MODEL_NAME = "yolov5s_rk3576.rknn";
static const char* LABEL_NAME = "coco_80_labels_list.txt";

// -------------------------------------------------------------------------
// 静态辅助函数：用于在独立线程中运行推理任务
// 必须传入 cv::Mat 的值拷贝（深拷贝），确保数据在线程中安全
// -------------------------------------------------------------------------
static std::vector<DetectResult> thread_infer_task(YoloDetector* det, cv::Mat input_img, int w, int h) {
    std::vector<DetectResult> res;
    // YoloDetector::detect 内部使用 RGA 读取 input_img.data
    // input_img 在这里是独立的内存副本，主线程修改上一帧不会影响这里
    det->detect(input_img.data, w, h, res);
    return res;
}

NpuConsumer::NpuConsumer(ThreadSafeQueue<FramePacket>& queue,AAssetManager* asset_manager) : queue_(queue), asset_manager_(asset_manager) {

    //yolo_detector_ = std::unique_ptr<YoloDetector>(new YoloDetector());
    // 初始化 NPU_CORE_NUM 个检测器实例
    // RKNN 驱动会自动将这些 context 分配到不同的 NPU 核心以实现负载均衡
    for (int i = 0; i < NPU_CORE_NUM; ++i) {
        detectors_.push_back(std::unique_ptr<YoloDetector>(new YoloDetector()));
        // 初始化空的 future
        futures_.push_back(std::future<std::vector<DetectResult>>());
    }
}

NpuConsumer::~NpuConsumer() {
    stop();
    if (window_) ANativeWindow_release(window_);
    if (sws_ctx_) sws_freeContext(sws_ctx_);
    if (rgba_buffer_) av_freep(&rgba_buffer_);
    if (rgba_frame_) av_frame_free(&rgba_frame_);
}

void NpuConsumer::start() {
    if (is_running_) return;
    is_running_ = true;
    thread_ = std::thread(&NpuConsumer::renderLoop, this);
}

void NpuConsumer::stop() {
    if (!is_running_) return;
    is_running_ = false;
    if (thread_.joinable()) thread_.join();
    __android_log_print(ANDROID_LOG_INFO, TAG, "Consumer stopped.");
}

void NpuConsumer::setWindow(ANativeWindow *window) {
    if (window_) ANativeWindow_release(window_);
    window_ = window;
    if (window_) {
        ANativeWindow_acquire(window_);
        window_ready_ = true;
        __android_log_print(ANDROID_LOG_INFO, TAG, "ANativeWindow has been set.");
    } else {
        window_ready_ = false;
    }
}

/**
 * @brief 简化的消费者循环
 */
//void NpuConsumer::renderLoop() {
//    __android_log_print(ANDROID_LOG_INFO, TAG, "Render loop started.");
//
//    // 初始化 FPS 计时器
//    last_fps_time_ = std::chrono::steady_clock::now();
//
//    // --- 1. 初始化 YOLO 模型 (从 Assets 加载) ---
//    if (yolo_detector_ && asset_manager_) {
//        // init 的后两个参数是输入图片的宽高，传 0 表示在 detect 时动态获取
//        // 这里传入 asset_manager 和 文件名
//        int ret = yolo_detector_->init(asset_manager_, MODEL_NAME, 0, 0);
//
//        if (ret == 0) {
//            detector_ready_ = true;
//            __android_log_print(ANDROID_LOG_INFO, TAG, "YoloDetector initialized successfully.");
//
//            // 加载标签文件
//            if (yolo_detector_->loadLabels(asset_manager_, LABEL_NAME) == 0) {
//                __android_log_print(ANDROID_LOG_INFO, TAG, "Labels loaded successfully.");
//            } else {
//                __android_log_print(ANDROID_LOG_WARN, TAG, "Failed to load labels: %s", LABEL_NAME);
//            }
//
//        } else {
//            detector_ready_ = false;
//            __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to initialize YoloDetector. Check assets.");
//        }
//    } else {
//        __android_log_print(ANDROID_LOG_ERROR, TAG, "Detector or AssetManager is null!");
//    }
//
//
//    __android_log_print(ANDROID_LOG_INFO, TAG, "Waiting for native window...");
//    while (is_running_ && !window_ready_) {
//        std::this_thread::sleep_for(std::chrono::milliseconds(10));
//    }
//
//    if (!is_running_)
//        return;
//
//    __android_log_print(ANDROID_LOG_INFO, TAG, "Native window is ready. Starting main loop.");
//
//    while (is_running_) {
//        FramePacket packet;
//        if (!queue_.wait_and_pop(packet)) {
//            if (is_running_) continue;
//            else break;
//        }
//
//        AVFrame* src_frame = packet.frame;
//        if (!src_frame) continue;
//
//        // --- 3. 格式转换 (YUV -> RGBA) ---
//        // 只有当尺寸变化或首次运行时才初始化 SWS 上下文
//        if (!sws_ctx_ || render_width_ != src_frame->width || render_height_ != src_frame->height) {
//            if (sws_ctx_) sws_freeContext(sws_ctx_);
//            if (rgba_frame_) av_frame_free(&rgba_frame_);
//            if (rgba_buffer_) av_freep(&rgba_buffer_);
//
//            render_width_ = src_frame->width;
//            render_height_ = src_frame->height;
//
//            // 输入：YUV
//            // 输出：RGBA (Android Window 需要，RK3576 RGA 也支持)
//            sws_ctx_ = sws_getContext(
//                    src_frame->width, src_frame->height, (AVPixelFormat)src_frame->format,
//                    render_width_, render_height_, AV_PIX_FMT_RGBA,
//                    SWS_BILINEAR, nullptr, nullptr, nullptr);
//
//            rgba_frame_ = av_frame_alloc();
//            // 计算 RGBA buffer 大小
//            int num_bytes = av_image_get_buffer_size(AV_PIX_FMT_RGBA, render_width_, render_height_, 1);
//            rgba_buffer_ = (uint8_t*)av_malloc(num_bytes * sizeof(uint8_t));
//            // 关联 buffer 到 frame
//            av_image_fill_arrays(rgba_frame_->data, rgba_frame_->linesize, rgba_buffer_,
//                                 AV_PIX_FMT_RGBA, render_width_, render_height_, 1);
//        }
//
//        auto t1 = std::chrono::steady_clock::now();
//        // 执行转换：现在 rgba_frame_->data[0] 里就是完整的 RGBA 图像数据
//        sws_scale(sws_ctx_, (uint8_t const * const *)src_frame->data, src_frame->linesize, 0,
//                  src_frame->height, rgba_frame_->data, rgba_frame_->linesize);
//
//
//        // 1. 将 RGBA 缓冲区包装为 cv::Mat (零拷贝)
//        // CV_8UC4 表示 8位无符号 4通道 (RGBA)
//        // linesize[0] 是步长(Stride)，非常重要，防止图像倾斜
//        cv::Mat cv_img(render_height_, render_width_, CV_8UC4, rgba_frame_->data[0], rgba_frame_->linesize[0]);
//
//        // 2. 计算 FPS
//        frame_count_++;
//        auto now = std::chrono::steady_clock::now();
//        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_fps_time_).count();
//        if (elapsed >= 1000) { // 每秒更新一次
//            current_fps_ = frame_count_ * 1000.0f / elapsed;
//            frame_count_ = 0;
//            last_fps_time_ = now;
//        }
//
//        auto t2 = std::chrono::steady_clock::now();
//
//        auto t3 = std::chrono::steady_clock::now();
//        // --- 4. YOLO 推理 ---
//        if (detector_ready_) {
//            std::vector<DetectResult> results;
//            // 直接使用 RGBA 数据进行推理
//            // Detect 内部会使用 RGA 将其缩放并转为 RGB 给 NPU
//            int ret = yolo_detector_->detect(rgba_frame_->data[0], render_width_, render_height_, results);
//
//
////            //使用CPU简单绘制框
////            if (ret == 0) {
////                // --- 5. 绘制结果 ---
////                // 直接在 rgba_frame_ 的内存上画框
////                for (const auto& res : results) {
////                    int w = res.box.right - res.box.left;
////                    int h = res.box.bottom - res.box.top;
////                    // 绘制红色矩形 (RGBA: R=FF, G=00, B=00, A=FF -> 0xFF0000FF)
////                    drawRect(rgba_frame_->data[0], render_width_, render_height_,
////                             res.box.left, res.box.top, w, h, 0xFF0000FF);
////
////                    // (可选) 打印检测到的物体
////                     const char* label = yolo_detector_->getLabelName(res.id);
////                     __android_log_print(ANDROID_LOG_DEBUG, TAG, "Obj: %s (%.2f)", label, res.score);
////                }
////            }
//
//            t3 = std::chrono::steady_clock::now();
//            if (ret == 0) {
//                for (const auto& res : results) {
//                    // --- 绘制矩形框 ---
//                    int x = res.box.left;
//                    int y = res.box.top;
//                    int w = res.box.right - res.box.left;
//                    int h = res.box.bottom - res.box.top;
//
//                    // RGBA 颜色: Scalar(R, G, B, A) -> 注意 OpenCV Mat 如果是 CV_8UC4, 顺序对应内存顺序
//                    // 我们的内存是 RGBA (由 sws_scale 生成)
//                    // 所以 Scalar(255, 0, 0, 255) = 红色, 不透明
//                    cv::rectangle(cv_img, cv::Rect(x, y, w, h), cv::Scalar(255, 0, 0, 255), 3);
//
//                    // --- 准备文本: "Person 0.85" ---
//                    const char* label = yolo_detector_->getLabelName(res.id);
//                    std::string text = std::string(label) + " " + std::to_string(res.score).substr(0, 4);
//
//                    // --- 绘制文本背景 (为了看清楚字) ---
//                    int baseline = 0;
//                    cv::Size textSize = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
//                    // 确保文字不跑出屏幕上方
//                    int textY = y - 5;
//                    if (textY < textSize.height) textY = y + h + textSize.height + 5;
//
//                    cv::rectangle(cv_img,
//                                  cv::Rect(x, textY - textSize.height - 2, textSize.width, textSize.height + baseline),
//                                  cv::Scalar(255, 0, 0, 255), // 红色背景
//                                  cv::FILLED);
//
//                    // --- 绘制文本 (白色) ---
//                    // Scalar(255, 255, 255, 255)
//                    cv::putText(cv_img, text, cv::Point(x, textY),
//                                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255, 255), 2);
//
//                }
//            }
//        }
//
//        auto t4 = std::chrono::steady_clock::now();
//        // 4. 在左上角绘制 FPS
//        std::string fps_text = "FPS: " + std::to_string((int)current_fps_);
//        cv::putText(cv_img, fps_text, cv::Point(20, 50),
//                    cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(0, 255, 0, 255), 2); // 绿色
//
//        // =================================================================
//        // 绘制结束，cv_img 的修改直接作用于 rgba_frame_->data[0]
//        // =================================================================
//
//        // 计算毫秒
//        long sws_time = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
//        long npu_time = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();
//        long draw_time = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();
//
//        // 仅在检测到物体时打印，防止刷屏
//         __android_log_print(ANDROID_LOG_DEBUG, TAG, "Time: SWS=%ldms, NPU=%ldms, Draw=%ldms", sws_time, npu_time, draw_time);
//
//        // --- 6. 上屏显示 (ANativeWindow) ---
//        if (window_) {
//            ANativeWindow_setBuffersGeometry(window_, render_width_, render_height_, WINDOW_FORMAT_RGBA_8888);
//            ANativeWindow_Buffer window_buffer;
//
//            if (ANativeWindow_lock(window_, &window_buffer, nullptr) == 0) {
//                uint8_t* dst = (uint8_t*)window_buffer.bits;
//                uint8_t* src = rgba_frame_->data[0];
//                int dst_stride = window_buffer.stride * 4; // RGBA = 4 bytes
//                int src_stride = rgba_frame_->linesize[0];
//
//                // 逐行拷贝
//                for (int h = 0; h < render_height_; ++h) {
//                    memcpy(dst + h * dst_stride, src + h * src_stride, render_width_ * 4);
//                }
//
//                ANativeWindow_unlockAndPost(window_);
//            }
//        }
//
//        // --- 7. 释放源帧 ---
//        av_frame_free(&src_frame);
//    }
//
//    __android_log_print(ANDROID_LOG_INFO, TAG, "Render loop finished.");
//
//
////  这里是是解码完的数据直接显示在屏幕上
////        if (packet.frame) {
////            render(packet.frame);
////            // *** 关键：消费者负责释放 AVFrame ***
////            av_frame_free(&packet.frame);
////        }
////    }
////    __android_log_print(ANDROID_LOG_INFO, TAG, "Render loop finished.");
//}

// -------------------------------------------------------------------------
//  核心渲染循环：显示与推理并行
// -------------------------------------------------------------------------
void NpuConsumer::renderLoop() {
    __android_log_print(ANDROID_LOG_INFO, TAG, "Render loop started.");

    // --- 1. 初始化所有 YOLO 模型 ---
    bool all_ready = true;
    if (asset_manager_) {
        for (int i = 0; i < detectors_.size(); ++i) {
            int ret = detectors_[i]->init(asset_manager_, MODEL_NAME, 0, 0);
            if (ret == 0) {
                detectors_[i]->loadLabels(asset_manager_, LABEL_NAME);
            } else {
                all_ready = false;
                __android_log_print(ANDROID_LOG_ERROR, TAG, "Detector[%d] init failed.", i);
            }
        }
    } else {
        all_ready = false;
    }
    detector_ready_ = all_ready;

    // --- 2. 等待窗口就绪 ---
    while (is_running_ && !window_ready_) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!is_running_) return;

    // FPS 统计变量
    long frame_count = 0;
    auto last_fps_time = std::chrono::steady_clock::now();
    float current_fps = 0.0f;

    while (is_running_) {
        FramePacket packet;
        // 阻塞等待新帧
        if (!queue_.wait_and_pop(packet)) {
            if (is_running_) continue; else break;
        }

        AVFrame* src_frame = packet.frame;
        if (!src_frame) continue;

        // --- 3. 格式转换 (YUV -> RGBA) ---
        if (!sws_ctx_ || render_width_ != src_frame->width || render_height_ != src_frame->height) {
            // 重置 SWS 上下文
            if (sws_ctx_) sws_freeContext(sws_ctx_);
            if (rgba_frame_) av_frame_free(&rgba_frame_);
            if (rgba_buffer_) av_freep(&rgba_buffer_);

            render_width_ = src_frame->width;
            render_height_ = src_frame->height;

            sws_ctx_ = sws_getContext(
                    src_frame->width, src_frame->height, (AVPixelFormat)src_frame->format,
                    render_width_, render_height_, AV_PIX_FMT_RGBA,
                    SWS_BILINEAR, nullptr, nullptr, nullptr);

            rgba_frame_ = av_frame_alloc();
            int num_bytes = av_image_get_buffer_size(AV_PIX_FMT_RGBA, render_width_, render_height_, 1);
            rgba_buffer_ = (uint8_t*)av_malloc(num_bytes * sizeof(uint8_t));
            av_image_fill_arrays(rgba_frame_->data, rgba_frame_->linesize, rgba_buffer_,
                                 AV_PIX_FMT_RGBA, render_width_, render_height_, 1);
        }

        // 执行转换
        sws_scale(sws_ctx_, (uint8_t const * const *)src_frame->data, src_frame->linesize, 0,
                  src_frame->height, rgba_frame_->data, rgba_frame_->linesize);

        // --- 4. 包装 OpenCV Mat (Zero-Copy) ---
        // cv_img 直接指向 rgba_frame_ 的内存，后续绘图直接作用于上屏数据
        cv::Mat cv_img(render_height_, render_width_, CV_8UC4, rgba_frame_->data[0], rgba_frame_->linesize[0]);

        // --- 5. 并行推理调度 ---
        if (detector_ready_) {

            // A. 检查是否有已完成的任务，回收结果
            for (int i = 0; i < NPU_CORE_NUM; ++i) {
                // wait_for(0) 非阻塞检查
                if (futures_[i].valid() && futures_[i].wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                    std::vector<DetectResult> new_results = futures_[i].get();
                    // 只有检测到物体才更新显示，避免画面闪烁（可选策略）
                    // 这里选择直接更新，即使为空（表示没物体了）
                    last_ready_results_ = new_results;
                }
            }

            // B. 寻找空闲核心提交新任务
            int target_idx = -1;
            // 尝试 NPU_CORE_NUM 次
            for (int i = 0; i < NPU_CORE_NUM; ++i) {
                int idx = (current_det_index_ + i) % NPU_CORE_NUM;
                bool is_idle = !futures_[idx].valid() ||
                               (futures_[idx].wait_for(std::chrono::milliseconds(0)) == std::future_status::ready);
                if (is_idle) {
                    target_idx = idx;
                    break;
                }
            }

            // C. 提交任务
            if (target_idx != -1) {
                // 【关键】必须深拷贝 (Clone)，因为 cv_img 内存马上会被下一帧覆盖
                // async_input 的生命周期会被 std::async 的线程接管
                cv::Mat async_input = cv_img.clone();
                YoloDetector* det_ptr = detectors_[target_idx].get();

                // 启动异步线程
                futures_[target_idx] = std::async(std::launch::async,
                                                  thread_infer_task,
                                                  det_ptr,
                                                  async_input,
                                                  render_width_,
                                                  render_height_);

                // 更新轮询索引
                current_det_index_ = (target_idx + 1) % NPU_CORE_NUM;
            }

            // D. 绘制最近一次结果 (解耦显示与推理)
            for (const auto& res : last_ready_results_) {
                int x = res.box.left;
                int y = res.box.top;
                int w = res.box.right - res.box.left;
                int h = res.box.bottom - res.box.top;

                // 绘制矩形 (黄色: R=255, G=255, B=0, A=255 -> OpenCV Scalar(B,G,R,A) -> (0, 255, 255, 255))
                // 注意：sws_scale 输出通常是 RGBA 顺序
                // 如果颜色不对，尝试 Scalar(255, 255, 0, 255)
                cv::rectangle(cv_img, cv::Rect(x, y, w, h), cv::Scalar(0, 255, 255, 255), 3);

                // 准备标签文本
                const char* label = detectors_[0]->getLabelName(res.id);
                std::string text = std::string(label) + " " + std::to_string(res.score).substr(0, 4);

                // 绘制文本背景
                int baseline = 0;
                cv::Size textSize = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
                int textY = y - 5;
                if (textY < textSize.height) textY = y + h + textSize.height + 5;

                cv::rectangle(cv_img,
                              cv::Rect(x, textY - textSize.height - 2, textSize.width, textSize.height + baseline),
                              cv::Scalar(0, 255, 255, 255), cv::FILLED); // 黄色背景

                // 绘制黑色文字
                cv::putText(cv_img, text, cv::Point(x, textY),
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0, 255), 2);
            }
        }

        // --- 6. 计算并绘制 FPS ---
        frame_count++;
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_fps_time).count();
        if (elapsed >= 1000) {
            current_fps = frame_count * 1000.0f / elapsed;
            frame_count = 0;
            last_fps_time = now;
        }

        std::string fps_text = "FPS: " + std::to_string((int)current_fps);
        int baseLine = 0;
        double fontScale = 1.2;
        int thickness = 2;
        cv::Size textSize = cv::getTextSize(fps_text, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseLine);

        // 计算右上角坐标
        int textX = render_width_ - textSize.width - 20;
        int textY = textSize.height + 20;

        // 绘制绿色 FPS
        cv::putText(cv_img, fps_text, cv::Point(textX, textY),
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(0, 255, 0, 255), thickness);


        // --- 7. 上屏显示 ---
        if (window_) {
            ANativeWindow_setBuffersGeometry(window_, render_width_, render_height_, WINDOW_FORMAT_RGBA_8888);
            ANativeWindow_Buffer window_buffer;

            if (ANativeWindow_lock(window_, &window_buffer, nullptr) == 0) {
                uint8_t* dst = (uint8_t*)window_buffer.bits;
                uint8_t* src = rgba_frame_->data[0];
                int dst_stride = window_buffer.stride * 4;
                int src_stride = rgba_frame_->linesize[0];

                // 逐行拷贝
                for (int h = 0; h < render_height_; ++h) {
                    memcpy(dst + h * dst_stride, src + h * src_stride, render_width_ * 4);
                }
                ANativeWindow_unlockAndPost(window_);
            }
        }

        av_frame_free(&src_frame);
    }
    __android_log_print(ANDROID_LOG_INFO, TAG, "Render loop finished.");
}

// 简单的 CPU 画框函数 (RGBA 格式)
void NpuConsumer::drawRect(uint8_t *pixels, int img_w, int img_h, int x, int y, int w, int h, uint32_t color) {
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    int x2 = x + w;
    int y2 = y + h;
    if (x2 >= img_w) x2 = img_w - 1;
    if (y2 >= img_h) y2 = img_h - 1;

    auto* buf = (uint32_t*)pixels;
    int thickness = 3;

    // 上下边
    for (int t = 0; t < thickness; t++) {
        if (y + t >= img_h || y2 - t < 0) break;
        for (int i = x; i <= x2; ++i) {
            buf[(y + t) * img_w + i] = color;     // Top
            buf[(y2 - t) * img_w + i] = color;    // Bottom
        }
    }

    // 左右边
    for (int t = 0; t < thickness; t++) {
        if (x + t >= img_w || x2 - t < 0) break;
        for (int j = y; j <= y2; ++j) {
            buf[j * img_w + (x + t)] = color;     // Left
            buf[j * img_w + (x2 - t)] = color;    // Right
        }
    }
}

/**
 * @brief 将解码后的 AVFrame 渲染到屏幕上。
 *        此函数不使用 OpenCV，直接利用 libswscale进行颜色空间转换。
 *
 * @param frame 指向一个有效的、由 FFmpeg 解码器生成的 AVFrame (YUV 格式)。
 */
void NpuConsumer::render(AVFrame* frame) {
    // 1. 安全性检查
    if (!window_ || !frame || frame->width <= 0 || frame->height <= 0) {
        // 如果窗口未就绪，或者传入的帧无效，则直接返回
        return;
    }

    // 打印日志，确认 render 函数被调用
    __android_log_print(ANDROID_LOG_INFO, TAG, "Rendering AVFrame w:%d h:%d format:%d", frame->width, frame->height, frame->format);

    // --- 2. 准备颜色空间转换 (YUV -> RGBA) ---

    // a. 延迟初始化或在视频尺寸/格式变化时，重新创建 SWS (SoftWare Scaling) 上下文
    if (!sws_ctx_ || render_width_ != frame->width || render_height_ != frame->height) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "Initializing or re-initializing SWS context.");

        // 释放旧的资源
        if (sws_ctx_) sws_freeContext(sws_ctx_);
        if (rgba_frame_) av_frame_free(&rgba_frame_);
        if (rgba_buffer_) av_freep(&rgba_buffer_);

        // 创建新的 SWS 上下文
        sws_ctx_ = sws_getContext(
                frame->width, frame->height, (AVPixelFormat)frame->format,  // 输入参数：尺寸和格式
                frame->width, frame->height, AV_PIX_FMT_RGBA,              // 输出参数：尺寸和格式
                SWS_BILINEAR, nullptr, nullptr, nullptr);

        if (!sws_ctx_) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to create SwsContext.");
            return;
        }

        // 为输出的 RGBA 帧分配内存
        rgba_frame_ = av_frame_alloc();
        int num_bytes = av_image_get_buffer_size(AV_PIX_FMT_RGBA, frame->width, frame->height, 1);
        rgba_buffer_ = (uint8_t*)av_malloc(num_bytes * sizeof(uint8_t));
        av_image_fill_arrays(rgba_frame_->data, rgba_frame_->linesize, rgba_buffer_, AV_PIX_FMT_RGBA, frame->width, frame->height, 1);

        // 保存当前尺寸，以便下次比较
        render_width_ = frame->width;
        render_height_ = frame->height;
    }

    // b. 执行颜色空间转换
    sws_scale(sws_ctx_, (uint8_t const * const *)frame->data, frame->linesize, 0,
              frame->height, rgba_frame_->data, rgba_frame_->linesize);

    // --- 3. 渲染到 ANativeWindow ---

    // a. 设置窗口缓冲区的尺寸和格式
    ANativeWindow_setBuffersGeometry(window_, render_width_, render_height_, WINDOW_FORMAT_RGBA_8888);

    ANativeWindow_Buffer window_buffer;
    // b. 锁定窗口缓冲区，准备写入
    if (ANativeWindow_lock(window_, &window_buffer, nullptr) == 0) {

        uint8_t* src_buffer = rgba_frame_->data[0];
        int src_stride = rgba_frame_->linesize[0];

        uint8_t* dst_buffer = static_cast<uint8_t*>(window_buffer.bits);
        int dst_stride = window_buffer.stride * 4;

        // c. 逐行拷贝图像数据
        int bytes_to_copy_per_row = std::min(src_stride, dst_stride);
        for (int h = 0; h < render_height_; ++h) {
            memcpy(dst_buffer + h * dst_stride, src_buffer + h * src_stride, bytes_to_copy_per_row);
        }

        // d. 解锁并提交缓冲区，图像显示在屏幕上
        ANativeWindow_unlockAndPost(window_);
        __android_log_print(ANDROID_LOG_VERBOSE, TAG, "Frame posted to screen.");

    } else {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to lock native window.");
    }
}