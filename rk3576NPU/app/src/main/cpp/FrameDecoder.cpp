//
// Created by xulong on 2025/11/20.
//

#include "FrameDecoder.h"
#include <android/log.h>

#define TAG "FrameDecoder"

FrameDecoder::FrameDecoder() = default;

FrameDecoder::~FrameDecoder() {
    if (packet_) av_packet_free(&packet_);
    if (codec_ctx_) avcodec_free_context(&codec_ctx_);
    __android_log_print(ANDROID_LOG_INFO, TAG, "Decoder released.");
}

bool FrameDecoder::initialize() {
    packet_ = av_packet_alloc();
    const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_MJPEG);
    codec_ctx_ = avcodec_alloc_context3(codec);
    if (avcodec_open2(codec_ctx_, codec, nullptr) < 0) return false;
    __android_log_print(ANDROID_LOG_INFO, TAG, "Decoder initialized.");
    return true;
}

AVFrame* FrameDecoder::decodeFrame(const uint8_t* data, size_t length) {
    av_packet_unref(packet_);
    if (av_new_packet(packet_, length) < 0) return nullptr;
    memcpy(packet_->data, data, length);

    if (avcodec_send_packet(codec_ctx_, packet_) < 0) return nullptr;

    // 创建一个新的 AVFrame 来接收解码数据
    AVFrame* decoded_frame = av_frame_alloc();
    if (!decoded_frame) return nullptr;

    int ret = avcodec_receive_frame(codec_ctx_, decoded_frame);
    if (ret == 0) {
        // 解码成功，返回这个新的 AVFrame
        return decoded_frame;
    }

    // 如果失败，释放我们创建的 AVFrame
    av_frame_free(&decoded_frame);
    return nullptr;
}