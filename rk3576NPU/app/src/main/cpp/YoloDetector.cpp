//
// Created by xulong on 2025/11/20.
//

#include "YoloDetector.h"
#include <android/log.h>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <set>

#include <sstream> // 用于读取文本

//#include "post_process.h"

#define TAG "YoloDetector"
// YOLO 模型参数配置
#define OBJ_CLASS_NUM 80
#define BOX_THRESH 0.25f
#define NMS_THRESH 0.45f
#define PROP_BOX_SIZE (5 + OBJ_CLASS_NUM)

YoloDetector::YoloDetector() {}

YoloDetector::~YoloDetector() {
    destroy();
}

int YoloDetector::init(AAssetManager* mgr,const char *model_name, int im_width, int im_height) {

    if (!mgr) return -1;

    __android_log_print(ANDROID_LOG_INFO, TAG, "Loading model from assets: %s", model_name);

    // 1. 打开 Asset
    AAsset* asset = AAssetManager_open(mgr, model_name, AASSET_MODE_BUFFER);
    if (!asset) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Failed to open asset: %s", model_name);
        return -1;
    }

    // 2. 获取大小和内容
    off_t model_len = AAsset_getLength(asset);
    const void* model_buffer = AAsset_getBuffer(asset);

    // RKNN init 需要传入 buffer。
    // 虽然 AAsset_getBuffer 返回的是 const，但 rknn_init 会内部拷贝或处理。
    // 为了安全起见，这里我们按照 rknn 的习惯，传入这个 buffer。
    // 如果 rknn_init 需要修改 buffer (flag非0时)，则需要 memcpy 出来。
    // 这里我们做一次 memcpy 以确保内存对齐和权限安全，虽然稍费内存但最稳妥。
    void* model_data = malloc(model_len);
    memcpy(model_data, model_buffer, model_len);

    // 关闭 asset
    AAsset_close(asset);



    // 3. RKNN Init
    int ret = rknn_init(&ctx_, model_data, model_len, 0, nullptr);
    free(model_data); // rknn_init 完成后，原始 buffer 可以释放

    if (ret < 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "rknn_init failed: %d", ret);
        return -1;
    }

    // 3. 查询输入输出
    rknn_input_output_num io_num;
    rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));

    // 假设只有一个输入，NHWC
    rknn_tensor_attr input_attr;
    input_attr.index = 0;
    rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr));
    m_in_height_ = input_attr.dims[1]; // NHWC: h=dims[1], w=dims[2], c=dims[3]
    m_in_width_ = input_attr.dims[2];
    m_in_channel_ = input_attr.dims[3];

    __android_log_print(ANDROID_LOG_INFO, TAG, "Model Input: %dx%dx%d", m_in_width_, m_in_height_, m_in_channel_);

    // 4. 查询输出属性 (假设3个输出)
    for (int i = 0; i < 3; ++i) {
        output_attrs_[i].index = i;
        rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
        out_scales_.push_back(output_attrs_[i].scale);
        out_zps_.push_back(output_attrs_[i].zp);
    }

    // 5. 分配输入内存 (Zero-Copy)
    // 输入是 uint8，格式 RGB
    input_mem_ = rknn_create_mem(ctx_, input_attr.size_with_stride);
    input_attr.type = RKNN_TENSOR_UINT8;
    input_attr.fmt = RKNN_TENSOR_NHWC;
    rknn_set_io_mem(ctx_, input_mem_, &input_attr);

    // 绑定 RGA 目标到 RKNN 输入内存
    // 注意：RGA 需要 RGB888
    rga_dst_ = wrapbuffer_virtualaddr((void *)input_mem_->virt_addr, m_in_width_, m_in_height_, RK_FORMAT_RGB_888);

    // 6. 分配输出内存
    for (int i = 0; i < 3; ++i) {
        output_mems_[i] = rknn_create_mem(ctx_, output_attrs_[i].n_elems * sizeof(int8_t));
        output_attrs_[i].type = RKNN_TENSOR_INT8;
        rknn_set_io_mem(ctx_, output_mems_[i], &output_attrs_[i]);
    }

    created_ = true;
    return 0;
}

// 加载标签文件
int YoloDetector::loadLabels(AAssetManager* mgr, const char* label_file_name) {
    if (!mgr) return -1;

    AAsset* asset = AAssetManager_open(mgr, label_file_name, AASSET_MODE_BUFFER);
    if (!asset) return -1;

    off_t length = AAsset_getLength(asset);
    const char* buffer = (const char*)AAsset_getBuffer(asset);

    std::string content(buffer, length);
    AAsset_close(asset);

    // 按行分割
    std::stringstream ss(content);
    std::string line;
    labels_.clear();
    while (std::getline(ss, line)) {
        // 去除可能的 \r
        if (!line.empty() && line[line.size()-1] == '\r') {
            line.erase(line.size()-1);
        }
        labels_.push_back(line);
    }

    __android_log_print(ANDROID_LOG_INFO, TAG, "Loaded %zu labels", labels_.size());
    return 0;
}

const char* YoloDetector::getLabelName(int id) {
    if (id >= 0 && id < labels_.size()) {
        return labels_[id].c_str();
    }
    return "Unknown";
}

// ============================================================================
//  静态辅助函数 (用于 YOLO 后处理)
//  来源于 Rockchip 官方 Demo 逻辑
// ============================================================================

inline static int clamp(float val, int min, int max) {
    return val > min ? (val < max ? val : max) : min;
}

static float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static float unsigmoid(float y) {
    return -1.0f * logf((1.0f / y) - 1.0f);
}

inline static int32_t __clip(float val, float min, float max) {
    float f = val <= min ? min : (val >= max ? max : val);
    return (int32_t)f;
}

static int8_t qnt_f32_to_affine(float f32, int32_t zp, float scale) {
    float dst_val = (f32 / scale) + zp;
    int8_t res = (int8_t)__clip(dst_val, -128, 127);
    return res;
}

static float deqnt_affine_to_f32(int8_t qnt, int32_t zp, float scale) {
    return ((float)qnt - (float)zp) * scale;
}

static float CalculateOverlap(float xmin0, float ymin0, float xmax0, float ymax0, float xmin1, float ymin1, float xmax1, float ymax1) {
    float w = fmax(0.f, fmin(xmax0, xmax1) - fmax(xmin0, xmin1) + 1.0f);
    float h = fmax(0.f, fmin(ymax0, ymax1) - fmax(ymin0, ymin1) + 1.0f);
    float i = w * h;
    float u = (xmax0 - xmin0 + 1.0f) * (ymax0 - ymin0 + 1.0f) + (xmax1 - xmin1 + 1.0f) * (ymax1 - ymin1 + 1.0f) - i;
    return u <= 0.f ? 0.f : (i / u);
}

static int nms(int validCount, std::vector<float> &outputLocations, std::vector<int> classIds, std::vector<int> &order, int filterId, float threshold) {
    for (int i = 0; i < validCount; ++i) {
        if (order[i] == -1 || classIds[i] != filterId) {
            continue;
        }
        int n = order[i];
        for (int j = i + 1; j < validCount; ++j) {
            int m = order[j];
            if (m == -1 || classIds[i] != filterId) {
                continue;
            }
            float xmin0 = outputLocations[n * 4 + 0];
            float ymin0 = outputLocations[n * 4 + 1];
            float xmax0 = outputLocations[n * 4 + 0] + outputLocations[n * 4 + 2];
            float ymax0 = outputLocations[n * 4 + 1] + outputLocations[n * 4 + 3];

            float xmin1 = outputLocations[m * 4 + 0];
            float ymin1 = outputLocations[m * 4 + 1];
            float xmax1 = outputLocations[m * 4 + 0] + outputLocations[m * 4 + 2];
            float ymax1 = outputLocations[m * 4 + 1] + outputLocations[m * 4 + 3];

            float iou = CalculateOverlap(xmin0, ymin0, xmax0, ymax0, xmin1, ymin1, xmax1, ymax1);

            if (iou > threshold) {
                order[j] = -1;
            }
        }
    }
    return 0;
}

static int quick_sort_indice_inverse(std::vector<float> &input, int left, int right, std::vector<int> &indices) {
    float key;
    int key_index;
    int low = left;
    int high = right;
    if (left < right) {
        key_index = indices[left];
        key = input[left];
        while (low < high) {
            while (low < high && input[high] <= key) {
                high--;
            }
            input[low] = input[high];
            indices[low] = indices[high];
            while (low < high && input[low] >= key) {
                low++;
            }
            input[high] = input[low];
            indices[high] = indices[low];
        }
        input[low] = key;
        indices[low] = key_index;
        quick_sort_indice_inverse(input, left, low - 1, indices);
        quick_sort_indice_inverse(input, low + 1, right, indices);
    }
    return low;
}

// 单个 Grid 的处理逻辑
static int process(int8_t *input, int *anchor, int grid_h, int grid_w, int height, int width, int stride,
                   std::vector<float> &boxes, std::vector<float> &objProbs, std::vector<int> &classId,
                   float threshold, int32_t zp, float scale) {
    int validCount = 0;
    int grid_len = grid_h * grid_w;
    int8_t thres_i8 = qnt_f32_to_affine(threshold, zp, scale);

    for (int a = 0; a < 3; a++) {
        for (int i = 0; i < grid_h; i++) {
            for (int j = 0; j < grid_w; j++) {
                int8_t box_confidence = input[(PROP_BOX_SIZE * a + 4) * grid_len + i * grid_w + j];
                if (box_confidence >= thres_i8) {
                    int offset = (PROP_BOX_SIZE * a) * grid_len + i * grid_w + j;
                    int8_t *in_ptr = input + offset;
                    float box_x = (deqnt_affine_to_f32(*in_ptr, zp, scale)) * 2.0f - 0.5f;
                    float box_y = (deqnt_affine_to_f32(in_ptr[grid_len], zp, scale)) * 2.0f - 0.5f;
                    float box_w = (deqnt_affine_to_f32(in_ptr[2 * grid_len], zp, scale)) * 2.0f;
                    float box_h = (deqnt_affine_to_f32(in_ptr[3 * grid_len], zp, scale)) * 2.0f;

                    box_x = (box_x + j) * (float)stride;
                    box_y = (box_y + i) * (float)stride;
                    box_w = box_w * box_w * (float)anchor[a * 2];
                    box_h = box_h * box_h * (float)anchor[a * 2 + 1];

                    box_x -= (box_w / 2.0f);
                    box_y -= (box_h / 2.0f);

                    int8_t maxClassProbs = in_ptr[5 * grid_len];
                    int maxClassId = 0;
                    for (int k = 1; k < OBJ_CLASS_NUM; ++k) {
                        int8_t prob = in_ptr[(5 + k) * grid_len];
                        if (prob > maxClassProbs) {
                            maxClassId = k;
                            maxClassProbs = prob;
                        }
                    }
                    float max_class_prob = deqnt_affine_to_f32(maxClassProbs, zp, scale);
                    float box_prob = deqnt_affine_to_f32(box_confidence, zp, scale);
                    if (max_class_prob * box_prob > threshold) {
                        boxes.push_back(box_x);
                        boxes.push_back(box_y);
                        boxes.push_back(box_w);
                        boxes.push_back(box_h);
                        objProbs.push_back((max_class_prob * box_prob));
                        classId.push_back(maxClassId);
                        validCount++;
                    }
                }
            }
        }
    }
    return validCount;
}


// ============================================================================
//  YoloDetector 核心检测函数
// ============================================================================

int YoloDetector::detect(void *input_data, int img_w, int img_h, std::vector<DetectResult> &results) {
    if (!created_) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "Detector not created!");
        return -1;
    }

    // --------------------------------------------------------
    // 1. RGA 预处理 (Resize & Format Conversion)
    // --------------------------------------------------------

    // 封装源数据 (来自 FFmpeg/SWS 的 RGBA 数据)
    rga_src_ = wrapbuffer_virtualaddr(input_data, img_w, img_h, RK_FORMAT_RGBA_8888);

    // 计算缩放因子 (用于后续将 Box 坐标还原回原图)
    scale_w_ = (float)m_in_width_ / img_w;
    scale_h_ = (float)m_in_height_ / img_h;

    // 执行 RGA 操作：RGBA -> RGB888 并缩放到模型尺寸
    // 目标 buffer rga_dst_ 已经在 init() 中绑定到了 RKNN input memory
    int ret = imresize(rga_src_, rga_dst_);
    if (ret != IM_STATUS_SUCCESS) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "RGA Resize failed: %s", imStrError((IM_STATUS)ret));
        return -1;
    }

    // --------------------------------------------------------
    // 2. RKNN 推理
    // --------------------------------------------------------
    ret = rknn_run(ctx_, nullptr);
    if (ret < 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "rknn_run failed: %d", ret);
        return -1;
    }

    // --------------------------------------------------------
    // 3. 后处理 (Parsing Outputs)
    // --------------------------------------------------------

    // 标准 YOLOv5s Anchors
    int anchor0[6] = {10, 13, 16, 30, 33, 23};
    int anchor1[6] = {30, 61, 62, 45, 59, 119};
    int anchor2[6] = {116, 90, 156, 198, 373, 326};

    // 获取输出内存指针 (假设 INT8 量化模型)
    int8_t *input0 = (int8_t *)output_mems_[0]->virt_addr;
    int8_t *input1 = (int8_t *)output_mems_[1]->virt_addr;
    int8_t *input2 = (int8_t *)output_mems_[2]->virt_addr;

    std::vector<float> filterBoxes;
    std::vector<float> objProbs;
    std::vector<int> classIds;

    // 处理 Stride 8 (80x80 grid for 640 input)
    int stride0 = 8;
    int grid_h0 = m_in_height_ / stride0;
    int grid_w0 = m_in_width_ / stride0;
    process(input0, anchor0, grid_h0, grid_w0, m_in_height_, m_in_width_, stride0,
            filterBoxes, objProbs, classIds, BOX_THRESH, out_zps_[0], out_scales_[0]);

    // 处理 Stride 16 (40x40 grid)
    int stride1 = 16;
    int grid_h1 = m_in_height_ / stride1;
    int grid_w1 = m_in_width_ / stride1;
    process(input1, anchor1, grid_h1, grid_w1, m_in_height_, m_in_width_, stride1,
            filterBoxes, objProbs, classIds, BOX_THRESH, out_zps_[1], out_scales_[1]);

    // 处理 Stride 32 (20x20 grid)
    int stride2 = 32;
    int grid_h2 = m_in_height_ / stride2;
    int grid_w2 = m_in_width_ / stride2;
    process(input2, anchor2, grid_h2, grid_w2, m_in_height_, m_in_width_, stride2,
            filterBoxes, objProbs, classIds, BOX_THRESH, out_zps_[2], out_scales_[2]);

    int validCount = objProbs.size();

    // 如果没有检测到物体，直接返回
    results.clear();
    if (validCount <= 0) {
        return 0;
    }

    // --------------------------------------------------------
    // 4. NMS (Non-Maximum Suppression)
    // --------------------------------------------------------

    std::vector<int> indexArray;
    for (int i = 0; i < validCount; ++i) {
        indexArray.push_back(i);
    }

    // 按置信度排序
    quick_sort_indice_inverse(objProbs, 0, validCount - 1, indexArray);

    // 对每个类别分别做 NMS
    std::set<int> class_set(classIds.begin(), classIds.end());
    for (auto c : class_set) {
        nms(validCount, filterBoxes, classIds, indexArray, c, NMS_THRESH);
    }

    // --------------------------------------------------------
    // 5. 填充结果
    // --------------------------------------------------------

    for (int i = 0; i < validCount; ++i) {
        int n = indexArray[i];
        // 被 NMS 过滤掉的或者是无效索引
        if (n == -1) continue;

        float x1 = filterBoxes[n * 4 + 0];
        float y1 = filterBoxes[n * 4 + 1];
        float x2 = x1 + filterBoxes[n * 4 + 2];
        float y2 = y1 + filterBoxes[n * 4 + 3];
        int id = classIds[n];
        float obj_conf = objProbs[i];

        // 构造结果对象并还原坐标到原图尺寸
        DetectResult res;
        res.id = id;
        res.score = obj_conf;
        res.box.left = (int)(clamp(x1, 0, m_in_width_) / scale_w_);
        res.box.top = (int)(clamp(y1, 0, m_in_height_) / scale_h_);
        res.box.right = (int)(clamp(x2, 0, m_in_width_) / scale_w_);
        res.box.bottom = (int)(clamp(y2, 0, m_in_height_) / scale_h_);

        results.push_back(res);
    }

    return 0;
}

void YoloDetector::destroy() {
    if (input_mem_) rknn_destroy_mem(ctx_, input_mem_);
    for (int i = 0; i < 3; ++i) {
        if (output_mems_[i]) rknn_destroy_mem(ctx_, output_mems_[i]);
    }
    if (ctx_) rknn_destroy(ctx_);
    created_ = false;
}


