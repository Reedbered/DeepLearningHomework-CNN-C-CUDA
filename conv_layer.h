#pragma once
#include "layer.h"
#include <vector>

class Conv2D : public Layer {
private:
    int in_channels;   // 输入通道数 (如 MNIST 的灰度图为 1)
    int out_channels;  // 输出通道数 (即卷积核/特征图的个数)
    int kernel_size;   // 卷积核尺寸 (假设为正方形，如 3 表示 3x3)
    int in_h, in_w;    // 输入特征图的高和宽
    int out_h, out_w;  // 输出特征图的高和宽

    Tensor weights;    // 卷积核权重，扁平化存储。大小：out_channels * in_channels * kernel_size * kernel_size
    Tensor biases;     // 偏置项。大小：out_channels
    Tensor last_input; // 缓存前向传播的输入，供反向传播使用

public:
    // 构造函数：初始化网络层几何尺寸并进行参数随机初始化
    Conv2D(int in_c, int out_c, int k_size, int h, int w);

    // 前向传播：执行二维卷积计算
    Tensor forward(const Tensor& input) override;

    // 反向传播：计算输入梯度并利用随机梯度下降(SGD)更新卷积核权重与偏置
    Tensor backward(const Tensor& output_grad, float learning_rate) override;

    // 模型持久化：保存权重与偏置到二进制文件
    void save_weights(std::ofstream& out) override;

    // 模型持久化：从二进制文件加载权重与偏置
    void load_weights(std::ifstream& in) override;
};