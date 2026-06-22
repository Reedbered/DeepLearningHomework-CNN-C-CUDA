#pragma once
#include "tensor.h"
#include <string>

class MNISTLoader {
public:
    // 读取图像，归一化到 [0, 1]
    static std::vector<Tensor> load_images(const std::string& filename);
    // 读取标签
    static std::vector<int> load_labels(const std::string& filename);
private:
    // MNIST 数据是大端存储，需要转换为小端（你的电脑CPU大多是小端）
    static uint32_t swap_endian(uint32_t val);
};
