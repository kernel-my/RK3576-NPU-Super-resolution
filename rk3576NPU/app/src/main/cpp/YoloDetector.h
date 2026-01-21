//
// Created by xulong on 2025/11/20.
//

#ifndef RK3576_NPU_YOLODETECTOR_H
#define RK3576_NPU_YOLODETECTOR_H


#include <vector>
#include <string>
#include <android/asset_manager.h>
#include "rknpu2/rknn_api.h"
#include "rga/rga.h"
#include "rga/im2d.h"

// 定义检测结果结构体
struct DetectResult {
    int id;
    float score;
    struct {
        int left, top, right, bottom;
    } box;
};

class YoloDetector {
public:
    YoloDetector();
    ~YoloDetector();

    // 修改 init 签名，接收 AssetManager 和 文件名
    int init(AAssetManager* mgr, const char* model_name, int input_width, int input_height);

    // 新增：加载标签功能
    int loadLabels(AAssetManager* mgr, const char* label_file_name);

    // 获取标签名
    const char* getLabelName(int id);

    // 执行推理
    // input_data: RGBA 格式的图像数据 (通常来自 NpuConsumer)
    // img_w, img_h: 原始图像宽高
    // results: 输出结果列表
    int detect(void* input_data, int img_w, int img_h, std::vector<DetectResult>& results);

private:
    void destroy();
    int post_process(std::vector<DetectResult>& results);

private:
    rknn_context ctx_ = 0;
    bool created_ = false;

    // 模型输入参数
    int m_in_width_ = 0;
    int m_in_height_ = 0;
    int m_in_channel_ = 0;

    // RGA 缓冲区
    rga_buffer_t rga_src_;
    rga_buffer_t rga_dst_;

    // RKNN 内存
    rknn_tensor_mem* input_mem_ = nullptr;
    rknn_tensor_mem* output_mems_[3] = {nullptr};
    rknn_tensor_attr output_attrs_[3];

    // 后处理参数
    std::vector<float> out_scales_;
    std::vector<int32_t> out_zps_;

    // 保存当前的缩放比例，用于后处理还原坐标
    float scale_w_ = 1.0f;
    float scale_h_ = 1.0f;

    // 新增：存储标签
    std::vector<std::string> labels_;
};

#endif //RK3576_NPU_YOLODETECTOR_H
