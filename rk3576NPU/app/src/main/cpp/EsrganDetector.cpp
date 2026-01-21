//
// Created by xulong on 2025/11/21.
//

#include "EsrganDetector.h"
#include <android/log.h>
#include <cstdlib>
#include <cstring>
#include <chrono> // 用于耗时统计
#include <omp.h>  // 用于 OpenMP 多线程加速

#define TAG "EsrganDetector"

EsrganDetector::EsrganDetector() {}

EsrganDetector::~EsrganDetector() {
    destroy();
}

int EsrganDetector::init(AAssetManager* mgr, const char* model_name, rknn_core_mask core_mask) {
    if (!mgr) return -1;

    __android_log_print(ANDROID_LOG_INFO, TAG, "Loading SR model: %s", model_name);

    // 1. 加载模型文件
    AAsset* asset = AAssetManager_open(mgr, model_name, AASSET_MODE_BUFFER);
    if (!asset) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to open asset: %s", model_name);
        return -1;
    }
    off_t model_len = AAsset_getLength(asset);
    void* model_data = malloc(model_len);
    memcpy(model_data, AAsset_getBuffer(asset), model_len);
    AAsset_close(asset);

    // 2. 初始化 RKNN
    int ret = rknn_init(&ctx_, model_data, model_len, 0, nullptr);
    free(model_data);
    if (ret < 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "rknn_init failed: %d", ret);
        return -1;
    }

    // 设置核心绑定 (RK3576 建议绑定具体核心以利用多核优势)
    if (core_mask != RKNN_NPU_CORE_AUTO) {
        rknn_set_core_mask(ctx_, core_mask);
    }

    // 3. 查询输入参数
    rknn_tensor_attr input_attr;
    input_attr.index = 0;
    ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr));
    if (ret < 0) return -1;

    m_in_height_ = input_attr.dims[1];
    m_in_width_  = input_attr.dims[2];
    m_in_channel_ = input_attr.dims[3];

    // 4. 查询输出参数
    rknn_tensor_attr output_attr;
    output_attr.index = 0;
    ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attr, sizeof(output_attr));
    if (ret < 0) return -1;

    m_out_channel_ = output_attr.dims[1]; // 注意：RKNN 内部通常是 NCHW，但这里维度会被驱动修正
    m_out_height_  = output_attr.dims[2];
    m_out_width_   = output_attr.dims[3];

    __android_log_print(ANDROID_LOG_INFO, TAG, "Model Input: %dx%dx%d", m_in_width_, m_in_height_, m_in_channel_);
    // 注意：如果日志打印输出维度很奇怪(如 1x3x512x512)，不用担心，rknn_outputs_get 会帮我们转成 NHWC
    __android_log_print(ANDROID_LOG_INFO, TAG, "Model Output Dims: %d, %d, %d, %d",
                        output_attr.dims[0], output_attr.dims[1], output_attr.dims[2], output_attr.dims[3]);

    // =================================================================
    // 5. 配置【输入】Zero-Copy (零拷贝)
    // =================================================================
    // 申请 NPU 专用物理内存，并设置为模型的输入
    input_mem_ = rknn_create_mem(ctx_, input_attr.size_with_stride);

    // 明确告诉 NPU 输入数据的格式 (NHWC, UINT8, RGB)
    input_attr.type = RKNN_TENSOR_UINT8;
    input_attr.fmt = RKNN_TENSOR_NHWC;
    rknn_set_io_mem(ctx_, input_mem_, &input_attr);

    // 配置 RGA 目标 buffer，直接指向 NPU 的输入内存
    // RK_FORMAT_RGB_888 对应模型的 3 通道输入
    rga_dst_ = wrapbuffer_virtualaddr((void*)input_mem_->virt_addr, m_in_width_, m_in_height_, RK_FORMAT_RGB_888);

    // 【添加调试日志】非常重要！看日志里打印的是什么
    // 如果是 NCHW，dims 应该是 [1, 3, 720, 1280]
    __android_log_print(ANDROID_LOG_ERROR, TAG,
                        "Output Tensor Info: fmt=%d, dims=[%d, %d, %d, %d]",
                        output_attr.fmt,
                        output_attr.dims[0], output_attr.dims[1], output_attr.dims[2], output_attr.dims[3]);

    // =================================================================
    // 6. 【重要】输出端不使用 Zero-Copy
    // =================================================================
    // 为了修复花屏问题，我们不手动申请 output_mem_，而是让 rknn_outputs_get 自动管理。
    // 这样驱动会自动处理 NCHW -> NHWC 的排布转换和 FP16 -> UINT8 的量化转换。
    output_mem_ = nullptr;

    created_ = true;
    return 0;
}

int EsrganDetector::inference(void* input_data, int img_w, int img_h, std::vector<uint8_t>& out_image) {
    if (!created_ || !ctx_) return -1;

    // ==========================================
    // Timer 1: Start
    // ==========================================
    auto t_start = std::chrono::steady_clock::now();

    // ==========================================
    // 阶段 1: RGA 预处理 (硬件加速)
    // ==========================================
    // 1.1 封装源数据 (摄像头 RGBA8888)
    rga_src_ = wrapbuffer_virtualaddr(input_data, img_w, img_h, RK_FORMAT_RGBA_8888);

    // 1.2 封装目标数据 (指向 NPU Zero-Copy 输入内存, 格式 RGB888)
    // 确保目标尺寸与模型输入尺寸 (m_in_width_, m_in_height_) 一致
    rga_dst_ = wrapbuffer_virtualaddr((void*)input_mem_->virt_addr, m_in_width_, m_in_height_, RK_FORMAT_RGB_888);

    // 1.3 执行 RGA 操作: 缩放 + 格式转换 + 拷贝
    int ret = imresize(rga_src_, rga_dst_);
    if (ret <= 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "RGA imresize failed: %d", ret);
        return -1;
    }

    // ==========================================
    // Timer 2: RGA Done
    // ==========================================
    auto t_rga = std::chrono::steady_clock::now();

    // ==========================================
    // 阶段 2: NPU 推理
    // ==========================================
    // 数据已通过 RGA 写入 input_mem_，直接运行
    ret = rknn_run(ctx_, nullptr);
    if (ret < 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "rknn_run failed: %d", ret);
        return -1;
    }

    // ==========================================
    // Timer 3: NPU Done
    // ==========================================
    auto t_npu = std::chrono::steady_clock::now();

    // ==========================================
    // 阶段 3: 获取输出
    // ==========================================
    rknn_output outputs[1];
    memset(outputs, 0, sizeof(outputs));
    outputs[0].want_float = 0;  // 0: 强制转为 UINT8
    outputs[0].is_prealloc = 0; // 让驱动分配内存
    outputs[0].index = 0;

    ret = rknn_outputs_get(ctx_, 1, outputs, NULL);
    if (ret < 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "rknn_outputs_get failed: %d", ret);
        return -1;
    }

    // ==========================================
    // Timer 4: Get Output Done
    // ==========================================
    auto t_get = std::chrono::steady_clock::now();

    // ==========================================
    // 4. CPU 后处理 (NCHW -> RGBA + INT8修正)
    // ==========================================
    int width = m_out_width_;
    int height = m_out_height_;
    int out_size_rgba = width * height * 4;
    int plane_size = width * height;

    if (out_image.size() != out_size_rgba) out_image.resize(out_size_rgba);

    // 【修改点 1】源数据指针强转为 int8_t* (有符号)
    int8_t* output_raw = (int8_t*)outputs[0].buf;
    uint8_t* dst_rgba = out_image.data();

    // NCHW 指针
    int8_t* r_ptr = output_raw;
    int8_t* g_ptr = output_raw + plane_size;
    int8_t* b_ptr = output_raw + plane_size * 2;

#pragma omp parallel for
    for (int i = 0; i < plane_size; ++i) {
        int dst_idx = i * 4;

        // 【修改点 2】加上 128 的偏移量，恢复到 0-255 范围
        // 使用 int32 临时存储防止溢出，然后 clamp

        int r = (int)r_ptr[i] + 128;
        int g = (int)g_ptr[i] + 128;
        int b = (int)b_ptr[i] + 128;

        // 简单的防溢出保护 (虽然理论上+128就在0-255之间)
        if (r < 0) r = 0; else if (r > 255) r = 255;
        if (g < 0) g = 0; else if (g > 255) g = 255;
        if (b < 0) b = 0; else if (b > 255) b = 255;

        dst_rgba[dst_idx + 0] = (uint8_t)r;
        dst_rgba[dst_idx + 1] = (uint8_t)g;
        dst_rgba[dst_idx + 2] = (uint8_t)b;
        dst_rgba[dst_idx + 3] = 255;
    }

    rknn_outputs_release(ctx_, 1, outputs);
    // ==========================================
    // Timer 5: All Done
    // ==========================================
    auto t_end = std::chrono::steady_clock::now();

    // 计算耗时 (微秒 us)
    long time_rga = std::chrono::duration_cast<std::chrono::microseconds>(t_rga - t_start).count();
    long time_npu = std::chrono::duration_cast<std::chrono::microseconds>(t_npu - t_rga).count();
    long time_get = std::chrono::duration_cast<std::chrono::microseconds>(t_get - t_npu).count();
    long time_cpu = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_get).count();
    long time_total = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();

    // 打印性能日志 (Debug 级别)
    __android_log_print(ANDROID_LOG_DEBUG, TAG,
                        "Cost(us): Total=%ld | RGA=%ld | NPU=%ld | Get=%ld | CPU=%ld",
                        time_total, time_rga, time_npu, time_get, time_cpu);

    return 0;
}

void EsrganDetector::destroy() {
    // 释放 Zero-Copy 输入内存
    if (input_mem_) {
        rknn_destroy_mem(ctx_, input_mem_);
        input_mem_ = nullptr;
    }
    // output_mem_ 未使用，无需释放

    // 释放 Context
    if (ctx_) {
        rknn_destroy(ctx_);
        ctx_ = 0;
    }
    created_ = false;
}