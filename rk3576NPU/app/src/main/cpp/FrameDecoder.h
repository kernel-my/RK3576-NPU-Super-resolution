//
// Created by xulong on 2025/11/20.
//

#ifndef RK3576_NPU_FRAMEDECODER_H
#define RK3576_NPU_FRAMEDECODER_H


#include <opencv2/opencv.hpp>
extern "C"{
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
#include <libavutil/imgutils.h>
}

class FrameDecoder {
public:
    FrameDecoder();
    ~FrameDecoder();

    bool initialize();

    // 返回解码后的 AVFrame 指针，如果失败则返回 nullptr
    // 调用者需要负责释放返回的 AVFrame
    AVFrame* decodeFrame(const uint8_t* data, size_t length);

private:
    AVCodecContext* codec_ctx_ = nullptr;
    AVFrame* frame_ = nullptr;
    AVPacket* packet_ = nullptr;
};

#endif //RK3576_NPU_FRAMEDECODER_H
