#pragma once
#include "tensor.h"
#include <fstream> // 引入文件流

class Layer {
public:
    virtual ~Layer() = default;
    virtual Tensor forward(const Tensor& input) = 0;
    virtual Tensor backward(const Tensor& output_grad, float learning_rate) = 0;

    // 新增：模型保存与读取接口
    virtual void save_weights(std::ofstream& out) {}
    virtual void load_weights(std::ifstream& in) {}
};