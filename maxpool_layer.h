#pragma once
#include "layer.h"
#include <vector>

class MaxPool2D : public Layer {
private:
    int channels;      // 输入/输出通道数 (池化操作不改变通道轴)
    int in_h, in_w;    // 输入特征图的高和宽
    int pool_size;     // 池化窗口大小 (如 2 表示 2x2 窗口)
    int stride;        // 步长 (通常与 pool_size 相同，如 2)
    int out_h, out_w;  // 输出特征图的高和宽

    // 关键状态机制：用于记录前向传播时最大值产生的物理索引位置
    // 在反向传播时，作为“路由指针”精准地将梯度送回原位
    std::vector<int> max_indices;

public:
    // 构造函数
    MaxPool2D(int c, int h, int w, int p_size, int s);

    // 前向传播：下采样提取局部最大特征
    Tensor forward(const Tensor& input) override;

    // 反向传播：单点梯度路由回传
    Tensor backward(const Tensor& output_grad, float learning_rate) override;

    // 注意：池化层无任何可学习参数（无权重与偏置），无需重写 save/load 接口
};