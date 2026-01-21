//
// Created by xulong on 2025/11/21.
//

#ifndef RK3576_NPU_SRCONSUMER_H
#define RK3576_NPU_SRCONSUMER_H

#include <android/native_window.h>
#include <android/asset_manager.h>
#include <thread>
#include <atomic>
#include "ThreadSafeQueue.h"
#include "common.h"
#include "EsrganDetector.h"
#include "VideoRecorder.h"
#include <future>

extern "C" {
#include <libavutil/frame.h>
#include <libswscale/swscale.h>
#include <libavutil/imgutils.h>
 }

class SrConsumer {
public:
    SrConsumer(ThreadSafeQueue<FramePacket>& queue, AAssetManager* asset_manager);
    ~SrConsumer();

    void start();
    void stop();
    void setWindow(ANativeWindow* window);

private:
    void renderLoop();

    // 【新增】静态辅助函数，用于在线程中跑推理
    static int thread_infer_task(EsrganDetector* det, std::vector<uint8_t> in_data,
                                             int w, int h, std::vector<uint8_t>& out_buffer, int core_id);

    ThreadSafeQueue<FramePacket>& queue_;
    AAssetManager* asset_manager_;
    // 【修改】改为 Detector 列表
    std::vector<std::unique_ptr<EsrganDetector>> detectors_;

    // 【新增】用于异步获取结果
    std::vector<std::future<int>> futures_;
    // 【新增】每个 detector 对应的输出 buffer（因为不能多个线程写同一个 buffer）
    std::vector<std::vector<uint8_t>> output_buffers_;

    int current_det_index_ = 0; // 轮询索引

    std::thread thread_;
    std::atomic<bool> is_running_{false};

    ANativeWindow* window_ = nullptr;
    bool window_ready_ = false;

    // 格式转换相关 (YUV -> RGBA)
    SwsContext* sws_ctx_ = nullptr;
    AVFrame* rgba_frame_ = nullptr;
    uint8_t* rgba_buffer_ = nullptr;
    int input_width_ = 0;
    int input_height_ = 0;

    // 存放超分结果的 buffer
    std::vector<uint8_t> sr_result_buffer_;

    // 【新增】录制相关成员
    VideoRecorder recorder_origin_; // 录制原始画面
    VideoRecorder recorder_sr_;     // 录制超分画面

    bool need_record_ = true;       // 启动后自动录制标记
    int recorded_frames_ = 0;
    const int RECORD_FPS = 30;
    const int RECORD_DURATION_SEC = 10;
    const int TARGET_RECORD_FRAMES = RECORD_FPS * RECORD_DURATION_SEC;
};

#endif //RK3576_NPU_SRCONSUMER_H
