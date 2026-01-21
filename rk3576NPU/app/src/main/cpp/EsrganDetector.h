//
// Created by xulong on 2025/11/21.
//
//
// Created by xulong on 2025/11/21.
//

#ifndef RK3576_NPU_ESRGANDETECTOR_H
#define RK3576_NPU_ESRGANDETECTOR_H

#include <android/asset_manager.h>
#include <vector>
#include "rknpu2/rknn_api.h"
#include "rga/rga.h"
#include "rga/im2d.h"

class EsrganDetector {
public:
    EsrganDetector();
    ~EsrganDetector();

    // 初始化模型
    // core_mask: 指定运行在哪个 NPU 核心 (RKNN_NPU_CORE_0, 1, 2)
    int init(AAssetManager* mgr, const char* model_name, rknn_core_mask core_mask = RKNN_NPU_CORE_AUTO);

    // 执行推理
    // input_data: RGBA8888 格式的原始图像数据
    // img_w, img_h: 原始图像宽高
    // out_image: 接收 RGBA8888 格式的超分后图像
    int inference(void* input_data, int img_w, int img_h, std::vector<uint8_t>& out_image);

    // 获取模型输出尺寸
    int getOutputWidth() const { return m_out_width_; }
    int getOutputHeight() const { return m_out_height_; }

private:
    void destroy();

private:
    rknn_context ctx_ = 0;
    bool created_ = false;

    // 模型输入输出参数
    int m_in_width_ = 0;
    int m_in_height_ = 0;
    int m_in_channel_ = 0;

    int m_out_width_ = 0;
    int m_out_height_ = 0;
    int m_out_channel_ = 0;

    // Zero-Copy 内存句柄
    rknn_tensor_mem* input_mem_ = nullptr;
    rknn_tensor_mem* output_mem_ = nullptr;

    // RGA 句柄缓存
    rga_buffer_t rga_src_;
    rga_buffer_t rga_dst_;
};


#endif //RK3576_NPU_ESRGANDETECTOR_H
