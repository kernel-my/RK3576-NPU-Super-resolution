//
// Created by xulong on 2025/11/20.
//

#ifndef RK3576_NPU_COMMON_H
#define RK3576_NPU_COMMON_H

// 引入 AVFrame 的定义
extern "C" {
#include <libavutil/frame.h>
}

// 队列中传输的数据包结构
struct FramePacket {
    AVFrame* frame;
    // 未来可以添加时间戳或其他元数据
    // long timestamp;
};

#endif //RK3576_NPU_COMMON_H
