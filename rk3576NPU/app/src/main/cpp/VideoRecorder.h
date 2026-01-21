//
// Created by xulong on 2025/11/24.
//

#ifndef RK3576_NPU_VIDEORECORDER_H
#define RK3576_NPU_VIDEORECORDER_H
#pragma once

#include <string>
#include <vector>
#include <mutex>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswscale/swscale.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
}

class VideoRecorder {
public:
    VideoRecorder();
    ~VideoRecorder();

    // 初始化录制器
    // width, height: 视频宽高
    // fps: 帧率
    // filename: 保存路径 (例如 /data/data/com.example.../files/test.mp4)
    bool start(int width, int height, int fps, const std::string& filename);

    // 写入一帧 RGBA 数据
    bool writeFrame(const uint8_t* rgba_data);

    // 停止录制并保存文件
    void stop();

    bool isRecording() const { return is_recording_; }

private:
    void cleanUp();

    bool is_recording_ = false;
    int width_ = 0;
    int height_ = 0;
    int fps_ = 30;
    int frame_count_ = 0;

    AVFormatContext* fmt_ctx_ = nullptr;
    AVCodecContext* codec_ctx_ = nullptr;
    AVStream* stream_ = nullptr;
    AVFrame* frame_yuv_ = nullptr;
    SwsContext* sws_ctx_ = nullptr;
    std::mutex mutex_;
};
#endif //RK3576_NPU_VIDEORECORDER_H
