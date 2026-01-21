//
// Created by xulong on 2025/11/20.
//

#ifndef RK3576_NPU_NPUCONSUMER_H
#define RK3576_NPU_NPUCONSUMER_H

#include "common.h"
#include "ThreadSafeQueue.h"
#include <thread>
#include <chrono> // 用于时间计算
#include <future>
#include <android/native_window.h>
#include <atomic> // 引入 atomic
#include "YoloDetector.h" // 引入头文件
extern "C"{
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
#include <libavutil/imgutils.h>
}

class NpuConsumer {
public:
    NpuConsumer(ThreadSafeQueue<FramePacket>& queue, AAssetManager* asset_manager);
    ~NpuConsumer();

    void start();
    void stop();
    void setWindow(ANativeWindow* window);

private:
    void renderLoop(); // 重命名为 renderLoop 更贴切
    void render(AVFrame* frame);

    AAssetManager* asset_manager_ = nullptr;

    ThreadSafeQueue<FramePacket>& queue_;
    std::thread thread_;

    ANativeWindow* window_ = nullptr;
    std::atomic<bool> is_running_{false};
    std::atomic<bool> window_ready_{false};

    // 将 SWS 上下文移到消费者
    SwsContext* sws_ctx_ = nullptr;
    AVFrame* rgba_frame_ = nullptr;
    uint8_t* rgba_buffer_ = nullptr;
    int render_width_ = 0;
    int render_height_ = 0;

    // YOLO 检测器
    std::unique_ptr<YoloDetector> yolo_detector_;
    bool detector_ready_ = false;

    // 简单的画框函数
    void drawRect(uint8_t* pixels, int img_w, int img_h, int x, int y, int w, int h, uint32_t color);

    // --- 新增：FPS 计算相关 ---
    std::chrono::steady_clock::time_point last_fps_time_;
    int frame_count_ = 0;
    float current_fps_ = 0.0f;

    // 定义 NPU 核心数量 (RK3576 通常为 2)
    static const int NPU_CORE_NUM = 2;

    // 存储多个检测器实例
    std::vector<std::unique_ptr<YoloDetector>> detectors_;
    std::vector<std::future<std::vector<DetectResult>>> futures_;
    std::vector<DetectResult> last_ready_results_;
    int current_det_index_ = 0;

};

#endif //RK3576_NPU_NPUCONSUMER_H
