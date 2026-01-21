//
// Created by xulong on 2025/11/20.
//

#ifndef RK3576_NPU_CAMERAPRODUCER_H
#define RK3576_NPU_CAMERAPRODUCER_H


#include "common.h"
#include "ThreadSafeQueue.h"
#include "FrameDecoder.h"
#include <thread>
#include <libusb/libusb.h>
#include <vector>

// --- UVC 控制结构体和宏定义 ---
#define UVC_SET_CUR 0x01
#define UVC_GET_CUR 0x81
#define VS_PROBE_CONTROL 0x01
#define VS_COMMIT_CONTROL 0x02
typedef struct {
    uint16_t bmHint;
    uint8_t bFormatIndex;
    uint8_t bFrameIndex;
    uint32_t dwFrameInterval;
    uint16_t wKeyFrameRate;
    uint16_t wPFrameRate;
    uint16_t wCompQuality;
    uint16_t wCompWindowSize;
    uint16_t wDelay;
    uint32_t dwMaxVideoFrameSize;
    uint32_t dwMaxPayloadTransferSize;
    uint32_t dwClockFrequency;
    uint8_t bmFramingInfo;
    uint8_t bPreferedVersion;
    uint8_t bMinVersion;
    uint8_t bMaxVersion;
} __attribute__((packed)) uvc_probe_commit_data;

// 静态回调函数需要一个方法来访问类的成员
struct UsbCallbackContext {
    std::vector<uint8_t> frame_buffer;
    uint8_t last_fid = 0;
    FrameDecoder* decoder;
    ThreadSafeQueue<FramePacket>* queue;
    bool* is_running;
};

class CameraProducer {
public:
    CameraProducer(ThreadSafeQueue<FramePacket>& queue);
    ~CameraProducer();

    bool start(int fd, int vid, int pid);
    void stop();

private:
    void cameraLoop();

    ThreadSafeQueue<FramePacket>& queue_;
    std::thread thread_;
    bool is_running_ = false;

    libusb_context *usb_ctx_ = nullptr;
    libusb_device_handle *dev_handle_ = nullptr;
    int vid_, pid_;

};


#endif //RK3576_NPU_CAMERAPRODUCER_H
