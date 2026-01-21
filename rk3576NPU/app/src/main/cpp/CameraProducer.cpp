//
// Created by xulong on 2025/11/20.
//

#include "CameraProducer.h"
#include <android/log.h>
#include <vector>

#define TAG "CameraProducer"

/**
 * @brief libusb 的静态异步回调函数。
 *        当一个 isochronous transfer 完成时被调用。
 * @param transfer 指向已完成的 libusb_transfer。
 */
static void LIBUSB_CALL iso_callback(struct libusb_transfer *transfer) {
    auto* context = static_cast<UsbCallbackContext*>(transfer->user_data);

    if (transfer->status != LIBUSB_TRANSFER_COMPLETED) {
        // 传输错误处理
        __android_log_print(ANDROID_LOG_WARN, TAG, "Transfer status: %d", transfer->status);
        // 注意：通常在错误时也需要重新提交，或者在此处做清理。
        // 这里为了简化，如果非 Completed 且非 Cancelled，我们尝试释放或重试
        if (transfer->status == LIBUSB_TRANSFER_CANCELLED) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "LIBUSB_TRANSFER_CANCELLED!");
            *(context->is_running) = false; // 通知主循环退出
        }
        // 如果是其他错误，通常尝试重新提交比直接释放更好，防止管道断裂
        // 如果设备断开，停止整个线程
        if (transfer->status == LIBUSB_TRANSFER_NO_DEVICE) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "Device disconnected!");
            *(context->is_running) = false; // 通知主循环退出
        }

        // 释放当前 transfer
        delete[] transfer->buffer;
        libusb_free_transfer(transfer);
        return;
    }


    for (int i = 0; i < transfer->num_iso_packets; ++i) {
        struct libusb_iso_packet_descriptor *pack = &transfer->iso_packet_desc[i];

        if (pack->status != 0 || pack->actual_length == 0) continue;

        const uint8_t *data = libusb_get_iso_packet_buffer_simple(transfer, i);

        // 1. 修正：UVC头至少为2字节，而不是12字节
        if (pack->actual_length < 2) continue;

        // 2. 获取实际的头部长度
        uint8_t header_len = data[0];

        // 3. 再次检查包长度是否合法
        if (pack->actual_length < header_len) continue;

        uint8_t header_info = data[1];
        uint8_t current_fid = header_info & 0x01;

        // 计算负载数据的位置和长度
        const uint8_t* payload = data + header_len;
        int payload_len = pack->actual_length - header_len;

        // 4. 修正：先处理 FID 翻转，再检查 payload_len
        // 如果 FID 变了，说明上一帧结束了，或者是新的一帧开始了
        if (current_fid != context->last_fid) {
            // 如果缓冲区非空，说明收集到了上一帧的完整数据
            if (!context->frame_buffer.empty()) {
                AVFrame* decoded_frame = context->decoder->decodeFrame(
                        context->frame_buffer.data(), context->frame_buffer.size());

                if (decoded_frame) {
                    FramePacket packet;
                    packet.frame = decoded_frame;
                    context->queue->push(packet);
                } else {
                    // 解码失败（可能是 MJPEG 数据不完整），打印日志方便调试
                    __android_log_print(ANDROID_LOG_WARN, TAG, "Decode failed for frame size: %zu", context->frame_buffer.size());
                }
            }

            context->frame_buffer.clear();
            context->last_fid = current_fid;
        }

        // 5. 追加数据：只有当有实际负载时才追加
        if (payload_len > 0) {
            context->frame_buffer.insert(context->frame_buffer.end(), payload, payload + payload_len);
        }
    }

    // 重新提交传输
    if (*(context->is_running)) {
        if (libusb_submit_transfer(transfer) < 0) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to re-submit transfer");
            delete[] transfer->buffer;
            libusb_free_transfer(transfer);
        }
    } else {
        delete[] transfer->buffer;
        libusb_free_transfer(transfer);
    }
}

CameraProducer::CameraProducer(ThreadSafeQueue<FramePacket>& queue) : queue_(queue) {}

CameraProducer::~CameraProducer() {
    stop();
}

bool CameraProducer::start(int fd, int vid, int pid) {
    if (is_running_) return true;
    vid_ = vid;
    pid_ = pid;

    if (libusb_init(&usb_ctx_) < 0) return false;

    // 【添加这行】开启详细调试日志，这会把 libusb 内部错误打印到 Logcat
    //libusb_set_option(usb_ctx_, LIBUSB_OPTION_LOG_LEVEL, LIBUSB_LOG_LEVEL_DEBUG);

    if (libusb_wrap_sys_device(usb_ctx_, (intptr_t)fd, &dev_handle_) < 0) {
        libusb_exit(usb_ctx_);
        return false;
    }
    is_running_ = true;
    thread_ = std::thread(&CameraProducer::cameraLoop, this);
    return true;
}

void CameraProducer::stop() {
    if (!is_running_) return;
    is_running_ = false;
    if (thread_.joinable()) {
        thread_.join();
    }
    if (dev_handle_) {
        libusb_close(dev_handle_);
        dev_handle_ = nullptr;
    }
    if (usb_ctx_) {
        libusb_exit(usb_ctx_);
        usb_ctx_ = nullptr;
    }
    __android_log_print(ANDROID_LOG_INFO, TAG, "Producer stopped.");
}

/**
 * @brief 生产者线程的主循环函数。
 *        它负责所有底层的 USB 设备交互、配置、数据接收和解码。
 *        解码后的帧将被推入线程安全队列，供消费者使用。
 */
void CameraProducer::cameraLoop() {
    __android_log_print(ANDROID_LOG_INFO, TAG, "Producer thread started for VID:0x%x, PID:0x%x", vid_, pid_);

    // --- 1. 初始化此线程所需的资源 ---

    // 创建一个 FrameDecoder 实例，它的生命周期与此线程相同
    FrameDecoder decoder;
    if (!decoder.initialize()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to initialize FrameDecoder.");
        is_running_ = false; // 通知主线程启动失败
        return;
    }

    // 定义摄像头和USB传输的常量
    const int INTERFACE_NUMBER = 1;      // 视频流接口
    const int ALT_SETTING_NUMBER = 7;    // 最高带宽的备用设置
    const int ENDPOINT_ADDRESS = 0x81;   // 数据输入端点
    const int PACKET_SIZE = 3072;        // 每个isochronous packet的最大尺寸
    const int NUM_TRANSFERS = 32;        // 并发USB传输的数量，增加可提高鲁棒性
    const int NUM_PACKETS_PER_TRANSFER = 32; // 每个传输包含的数据包数量

    bool interface_claimed = false; // 标志位，用于确保在退出时正确释放资源

    // --- 2. 配置 USB 设备 ---

    // 解绑可能正在占用接口的默认内核驱动 (例如 uvcvideo)
    if (libusb_kernel_driver_active(dev_handle_, INTERFACE_NUMBER) == 1) {
        if (libusb_detach_kernel_driver(dev_handle_, INTERFACE_NUMBER) == 0) {
            __android_log_print(ANDROID_LOG_INFO, TAG, "Kernel driver detached successfully.");
        } else {
            __android_log_print(ANDROID_LOG_WARN, TAG, "Could not detach kernel driver.");
        }
    }

    // 声明我们将要使用的接口
    if (libusb_claim_interface(dev_handle_, INTERFACE_NUMBER) < 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to claim interface %d", INTERFACE_NUMBER);
        goto cleanup; // 失败则跳转到清理步骤
    }
    interface_claimed = true;
    __android_log_print(ANDROID_LOG_INFO, TAG, "Interface %d claimed.", INTERFACE_NUMBER);

    // 通过 UVC Probe/Commit 控制传输，来协商视频格式、分辨率和帧率
    {
        uvc_probe_commit_data probe_data;
        memset(&probe_data, 0, sizeof(probe_data));
        const int probe_data_len = 26; // UVC 1.0 规范
        probe_data.bFormatIndex = 1;      // 1 = MJPEG
        probe_data.bFrameIndex = 5;       // 8 = 1280x720  5 = 640x360
        probe_data.dwFrameInterval = 333333; // 30 FPS (10^7 / 333333)

        int ret;
        // a. SET_CUR Probe: 告诉设备我们想要的参数
        ret = libusb_control_transfer(dev_handle_, 0x21, UVC_SET_CUR, (VS_PROBE_CONTROL << 8), INTERFACE_NUMBER, (unsigned char*)&probe_data, probe_data_len, 1000);
        if (ret < probe_data_len) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "UVC SET_CUR Probe failed: %s", libusb_strerror((libusb_error)ret));
            goto cleanup;
        }
        // b. GET_CUR Probe: 获取设备实际支持的最佳参数
        ret = libusb_control_transfer(dev_handle_, 0xA1, UVC_GET_CUR, (VS_PROBE_CONTROL << 8), INTERFACE_NUMBER, (unsigned char*)&probe_data, probe_data_len, 1000);
        if (ret < probe_data_len) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "UVC GET_CUR Probe failed: %s", libusb_strerror((libusb_error)ret));
            goto cleanup;
        }
        __android_log_print(ANDROID_LOG_INFO, TAG, "UVC Probe successful. MaxPayloadSize: %d", probe_data.dwMaxPayloadTransferSize);

        // c. SET_CUR Commit: 使用协商后的参数，正式提交设置
        ret = libusb_control_transfer(dev_handle_, 0x21, UVC_SET_CUR, (VS_COMMIT_CONTROL << 8), INTERFACE_NUMBER, (unsigned char*)&probe_data, probe_data_len, 1000);
        if (ret < probe_data_len) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "UVC SET_CUR Commit failed: %s", libusb_strerror((libusb_error)ret));
            goto cleanup;
        }
        __android_log_print(ANDROID_LOG_INFO, TAG, "UVC Commit successful.");
    }

    // 设置 Alternate Setting 以启动高带宽的视频流
    if (libusb_set_interface_alt_setting(dev_handle_, INTERFACE_NUMBER, ALT_SETTING_NUMBER) < 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to set alt setting %d", ALT_SETTING_NUMBER);
        goto cleanup;
    }
    __android_log_print(ANDROID_LOG_INFO, TAG, "Alt setting %d set.", ALT_SETTING_NUMBER);

    // --- 3. 提交 USB 传输并进入主事件循环 ---
    {
        std::vector<libusb_transfer*> transfers;
        // 创建回调上下文，它的生命周期与 cameraLoop 相同
        UsbCallbackContext callback_context;
        callback_context.decoder = &decoder;
        callback_context.queue = &queue_;
        callback_context.is_running = &is_running_;

        // 分配并提交多个异步 isochronous transfer
        for (int i = 0; i < NUM_TRANSFERS; ++i) {
            auto* transfer = libusb_alloc_transfer(NUM_PACKETS_PER_TRANSFER);
            if (!transfer) continue;

            int buffer_size = PACKET_SIZE * NUM_PACKETS_PER_TRANSFER;
            auto* buffer = new unsigned char[buffer_size];

            // 填充 transfer 结构体
            libusb_fill_iso_transfer(transfer, dev_handle_, ENDPOINT_ADDRESS, buffer,
                                     buffer_size, NUM_PACKETS_PER_TRANSFER,
                                     iso_callback, &callback_context, 0); // 将上下文指针作为 user_data

            libusb_set_iso_packet_lengths(transfer, PACKET_SIZE);

            // 提交传输
            if (libusb_submit_transfer(transfer) < 0) {
                libusb_free_transfer(transfer);
                delete[] buffer;
            } else {
                transfers.push_back(transfer);
            }
        }
        __android_log_print(ANDROID_LOG_INFO, TAG, "Submitted %zu transfers.", transfers.size());

        // 进入主事件循环，等待并处理 USB 事件
        __android_log_print(ANDROID_LOG_INFO, TAG, "Starting event loop...");
        while (is_running_) {
            struct timeval tv = {0, 500000}; // 500ms 超时，允许循环能定期检查 is_running_ 标志
            int rc = libusb_handle_events_timeout_completed(usb_ctx_, &tv, nullptr);
            if (rc < 0) {
                __android_log_print(ANDROID_LOG_ERROR, TAG, "libusb_handle_events failed: %s", libusb_strerror((libusb_error)rc));
                break; // 出现严重错误，退出循环
            }
        }
        __android_log_print(ANDROID_LOG_INFO, TAG, "Event loop finished.");

        // --- 4. 线程退出前的清理 ---
        __android_log_print(ANDROID_LOG_INFO, TAG, "Cleaning up transfers...");
        for (auto* transfer : transfers) {
            libusb_cancel_transfer(transfer);
        }

        // 循环处理事件几次，以确保所有被取消的 transfer 都被正确回调和释放
        int i = 0;
        while (i < transfers.size() * 2 && i < 80) { // 增加上限以防死循环
            struct timeval tv = {0, 10000}; // 10ms timeout
            if (libusb_handle_events_timeout_completed(usb_ctx_, &tv, nullptr) < 0) break;
            i++;
        }
    }

    cleanup:
    // 统一的资源释放点
    if (interface_claimed) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "Releasing interface...");
        libusb_release_interface(dev_handle_, INTERFACE_NUMBER);
        libusb_attach_kernel_driver(dev_handle_, INTERFACE_NUMBER); // 将控制权还给内核
    }

    // cameraLoop 线程自己负责释放它所打开的 libusb 资源
    if (dev_handle_) {
        libusb_close(dev_handle_);
        dev_handle_ = nullptr;
    }
    if (usb_ctx_) {
        libusb_exit(usb_ctx_);
        usb_ctx_ = nullptr;
    }

    // FrameDecoder 会在 cameraLoop 结束时自动析构，释放 FFmpeg 资源
    __android_log_print(ANDROID_LOG_INFO, TAG, "Producer thread finished.");
}

