#include <jni.h>
#include <memory>
#include <android/log.h>
// 引入 Android NDK 的原生窗口头文件
#include <android/native_window_jni.h>
#include "common.h"
#include "ThreadSafeQueue.h"
#include "CameraProducer.h"
#include "NpuConsumer.h"
#include "SrConsumer.h"

#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>


#define TAG "NativeCamera"


// 线程安全队列，用于在生产者和消费者之间传递 FramePacket
static std::unique_ptr<ThreadSafeQueue<FramePacket>> g_queue;
// 摄像头生产者模块实例
static std::unique_ptr<CameraProducer> g_producer;
// NPU 消费者模块实例
//static std::unique_ptr<NpuConsumer> g_consumer;
static std::unique_ptr<SrConsumer> g_consumer;

// 在全局变量区域添加
static ANativeWindow* g_pending_window = nullptr; // 【新增】暂存窗口
// 我们需要把 AssetManager 传给 Consumer
static AAssetManager* g_asset_manager = nullptr;



/**
 * @brief JNI 函数：启动整个视频处理流水线。
 *        创建所有模块实例并启动生产者和消费者线程。
 *
 * @param fd 从 Java 层传递过来的 USB 设备文件描述符。
 * @param vid 设备的 Vendor ID。
 * @param pid 设备的 Product ID。
 */

extern "C"
JNIEXPORT void JNICALL
Java_com_example_rk3576_1npu_MainActivity_startCameraStream(JNIEnv *env, jobject thiz,
                                                            jobject asset_manager,jint file_descriptor, jint vid,
                                                            jint pid) {

    __android_log_print(ANDROID_LOG_INFO, TAG, "startCameraStream");
    // 如果生产者已在运行，则直接返回，防止重复启动
    if (g_producer) return;

    // 1. 获取原生 AssetManager 指针 (全局有效，不需要释放，但在 App 这里的生命周期内有效)
    // 注意：AAssetManager_fromJava 返回的指针不需要手动 delete
    g_asset_manager = AAssetManager_fromJava(env, asset_manager);

    g_queue.reset(new ThreadSafeQueue<FramePacket>());
    //g_consumer.reset(new NpuConsumer(*g_queue,g_asset_manager));
    g_consumer.reset(new SrConsumer(*g_queue, g_asset_manager));

    // 【关键】初始化消费者后，立即检查有没有暂存的窗口
    if (g_pending_window) {
        g_consumer->setWindow(g_pending_window);
        g_pending_window = nullptr; // 转移所有权给 consumer，清空暂存
        __android_log_print(ANDROID_LOG_INFO, TAG, "Cached surface applied to consumer.");
    }

    g_producer.reset(new CameraProducer(*g_queue));
    g_consumer->start();
    g_producer->start(file_descriptor, vid, pid);
}

extern "C"
JNIEXPORT void JNICALL
Java_com_example_rk3576_1npu_MainActivity_stopCameraStream(JNIEnv *env, jobject thiz) {
    // TODO: implement stopCameraStream()
    // 如果生产者不存在，则说明已经停止了
    if (!g_producer) return;

    // --- 优雅的关闭顺序 ---

    // 1. 首先停止生产者。
    //    这将停止向队列中放入新的数据。
    g_producer->stop();

    // 2. 关闭队列。
    //    这将唤醒任何正在等待队列数据的消费者线程，并让它们知道不会再有新数据了。
    g_queue->shutdown();

    // 3. 最后停止消费者。
    //    消费者在处理完队列中剩余的所有数据后，会检测到队列已关闭并自动退出。
    g_consumer->stop();

    // 4. 使用智能指针的 reset() 方法来销毁对象并释放内存。
    //    这会自动调用每个模块的析构函数。
    g_producer.reset();
    g_consumer.reset();
    g_queue.reset();
    __android_log_print(ANDROID_LOG_INFO, TAG, "stopCameraStream");

}

extern "C"
JNIEXPORT void JNICALL
Java_com_example_rk3576_1npu_MainActivity_setSurface(JNIEnv *env, jobject thiz, jobject surface) {
    // TODO: implement setSurface()

    // 如果传入 null，说明 Surface 被销毁
    if (!surface) {
        if (g_consumer) g_consumer->setWindow(nullptr);
        if (g_pending_window) {
            ANativeWindow_release(g_pending_window);
            g_pending_window = nullptr;
        }
        return;
    }

    // 从 Surface 获取 NativeWindow
    ANativeWindow* new_window = ANativeWindow_fromSurface(env, surface);

    // 如果消费者已经准备好，直接设置
    if (g_consumer) {
        g_consumer->setWindow(new_window);
        // 如果之前有暂存的，释放掉
        if (g_pending_window) {
            ANativeWindow_release(g_pending_window);
            g_pending_window = nullptr;
        }
    } else {
        // 【关键】消费者还没准备好，先暂存起来！
        if (g_pending_window) ANativeWindow_release(g_pending_window);
        g_pending_window = new_window;
        __android_log_print(ANDROID_LOG_INFO, TAG, "Surface cached (consumer not ready yet).");
    }
}


