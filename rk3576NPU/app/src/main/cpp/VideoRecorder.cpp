//
// Created by xulong on 2025/11/24.
//

#include "VideoRecorder.h"
#include <android/log.h>

#define TAG "VideoRecorder"

VideoRecorder::VideoRecorder() {}

VideoRecorder::~VideoRecorder() {
    stop();
}

bool VideoRecorder::start(int width, int height, int fps, const std::string& filename) {

    int ret = 0;

    std::lock_guard<std::mutex> lock(mutex_);
    if (is_recording_) return false;

    width_ = width;
    height_ = height;
    fps_ = fps;
    frame_count_ = 0;

    // 1. 初始化格式上下文
    avformat_alloc_output_context2(&fmt_ctx_, nullptr, "mp4", filename.c_str());
    if (!fmt_ctx_) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to create output context");
        return false;
    }

// 2. 查找编码器 (改用 MPEG4)
    const AVCodec* codec = avcodec_find_encoder(AV_CODEC_ID_MPEG4);
    if (!codec) {
        // 如果 MPEG4 也没有，再尝试 MJPEG (几乎万能)
        codec = avcodec_find_encoder(AV_CODEC_ID_MJPEG);
    }

    if (!codec) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Codec not found (tried MPEG4/MJPEG)");
        cleanUp();
        return false;
    }

    stream_ = avformat_new_stream(fmt_ctx_, codec);
    codec_ctx_ = avcodec_alloc_context3(codec);


    // 3. 配置编码参数
    codec_ctx_->width = width;
    codec_ctx_->height = height;
    codec_ctx_->time_base = {1, fps};
    codec_ctx_->framerate = {fps, 1};

    // MPEG4 也通常支持 YUV420P
    codec_ctx_->pix_fmt = AV_PIX_FMT_YUV420P;
    codec_ctx_->gop_size = 10;
    codec_ctx_->max_b_frames = 0;

    // 设置比特率 (很重要，否则画质可能很差)
    // 原始流: 640x360 -> 2Mbps
    // 超分流: 1280x720 -> 6Mbps
    codec_ctx_->bit_rate = (width * height > 640*360) ? 6000000 : 2000000;
    // 降低延迟和提升速度的预设
    av_opt_set(codec_ctx_->priv_data, "tune", "zerolatency", 0);

    // 全局头信息 (关键，否则有些播放器播不了)
    if (fmt_ctx_->oformat->flags & AVFMT_GLOBALHEADER) {
        codec_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }

    if (avcodec_open2(codec_ctx_, codec, nullptr) < 0) {
        // 打印具体的错误码
        char errbuf[64];
        av_strerror(ret, errbuf, 64);
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to open codec: %s", errbuf);
        cleanUp();
        return false;
    }

    avcodec_parameters_from_context(stream_->codecpar, codec_ctx_);

    // 4. 打开文件
    if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE)) {
        if (avio_open(&fmt_ctx_->pb, filename.c_str(), AVIO_FLAG_WRITE) < 0) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to open output file: %s", filename.c_str());
            cleanUp();
            return false;
        }
    }

    // 5. 写入文件头
    if (avformat_write_header(fmt_ctx_, nullptr) < 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to write header");
        cleanUp();
        return false;
    }

    // 6. 准备 YUV Frame 和 SWS Context
    frame_yuv_ = av_frame_alloc();
    frame_yuv_->format = codec_ctx_->pix_fmt;
    frame_yuv_->width = width;
    frame_yuv_->height = height;
    av_frame_get_buffer(frame_yuv_, 32);

    // 转换上下文: RGBA -> YUV420P
    sws_ctx_ = sws_getContext(width, height, AV_PIX_FMT_RGBA,
                              width, height, AV_PIX_FMT_YUV420P,
                              SWS_BILINEAR, nullptr, nullptr, nullptr);

    is_recording_ = true;
    __android_log_print(ANDROID_LOG_INFO, TAG, "Started recording: %s (%dx%d)", filename.c_str(), width, height);
    return true;
}

bool VideoRecorder::writeFrame(const uint8_t* rgba_data) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_recording_) return false;

    // 1. 格式转换 RGBA -> YUV
    // const uint8_t* srcSlice[] = { rgba_data };
    // int srcStride[] = { width_ * 4 };

    // 上面的写法在某些编译器下可能报错，改用更稳妥的强转
    const uint8_t* src_data = rgba_data;
    int src_stride = width_ * 4;

    sws_scale(sws_ctx_, &src_data, &src_stride, 0, height_,
              frame_yuv_->data, frame_yuv_->linesize);

    frame_yuv_->pts = frame_count_++;

    // 2. 发送给编码器
    int ret = avcodec_send_frame(codec_ctx_, frame_yuv_);
    if (ret < 0) return false;

    // 3. 从编码器获取包并写入文件
    AVPacket* pkt = av_packet_alloc();
    while (ret >= 0) {
        ret = avcodec_receive_packet(codec_ctx_, pkt);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
            break;
        } else if (ret < 0) {
            break;
        }

        // 转换时间基
        av_packet_rescale_ts(pkt, codec_ctx_->time_base, stream_->time_base);
        pkt->stream_index = stream_->index;

        av_interleaved_write_frame(fmt_ctx_, pkt);
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);

    return true;
}

void VideoRecorder::stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_recording_) return;

    // 写入文件尾
    if (fmt_ctx_) {
        av_write_trailer(fmt_ctx_);
    }

    cleanUp();
    is_recording_ = false;
    __android_log_print(ANDROID_LOG_INFO, TAG, "Recording stopped.");
}

void VideoRecorder::cleanUp() {
    if (frame_yuv_) av_frame_free(&frame_yuv_);
    if (sws_ctx_) sws_freeContext(sws_ctx_);
    if (codec_ctx_) avcodec_free_context(&codec_ctx_);
    if (fmt_ctx_) {
        if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE)) {
            avio_closep(&fmt_ctx_->pb);
        }
        avformat_free_context(fmt_ctx_);
        fmt_ctx_ = nullptr;
    }
}