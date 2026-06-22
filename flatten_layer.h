#pragma once
#include "layer.h"

class Flatten : public Layer {
public:
    // 构造函数：由于没有参数和维度变化计算，使用默认构造即可
    Flatten() = default;

    // 前向传播：将多维特征图展平为一维向量
    Tensor forward(const Tensor& input) override;

    // 反向传播：将全连接层传来的一维梯度，原样传回给池化层
    Tensor backward(const Tensor& output_grad, float learning_rate) override;

    // 无需重写 save_weights 和 load_weights，因为展平层没有可学习的参数
};
