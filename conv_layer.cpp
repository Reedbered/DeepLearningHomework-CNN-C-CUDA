#include "conv_layer.h"
#include <cmath>
#include <random>

// 声明外部的 CUDA 调度函数
std::vector<float> launch_conv2d_forward_cuda(
    const std::vector<float>& host_input,
    const std::vector<float>& host_weights,
    const std::vector<float>& host_biases,
    int in_c, int out_c, int k_size, int in_h, int in_w, int out_h, int out_w
);


Conv2D::Conv2D(int in_c, int out_c, int k_size, int h, int w)
    : in_channels(in_c), out_channels(out_c), kernel_size(k_size), in_h(h), in_w(w) {

    // 在步长(Stride)=1，无填充(Padding)的情况下，计算输出特征图的几何尺寸
    out_h = in_h - kernel_size + 1;
    out_w = in_w - kernel_size + 1;

    // 采用 Kaiming (He) 正态分布初始化，极其适合 ReLU 激活函数后的卷积层
    // 核心思想：方差应为 2.0 / 感受野输入神经元总数
    float scale = std::sqrt(2.0f / (in_channels * kernel_size * kernel_size));
    std::default_random_engine generator(42); // 固定种子方便复现
    std::normal_distribution<float> distribution(0.0, scale);

    // 调整数组大小并初始化
    weights.resize(out_channels * in_channels * kernel_size * kernel_size);
    biases.resize(out_channels, 0.0f);
    for (float& w : weights) w = distribution(generator);
}

//Tensor Conv2D::forward(const Tensor& input) {
//    last_input = input; // 备份输入
//    Tensor output(out_channels * out_h * out_w, 0.0f);
//
//    // 六重计算循环：CNN 核心的滑动窗口互相关运算
//    for (int oc = 0; oc < out_channels; ++oc) {
//        for (int oh = 0; oh < out_h; ++oh) {
//            for (int ow = 0; ow < out_w; ++ow) {
//
//                float sum = biases[oc]; // 初始值为当前输出通道的偏置
//
//                for (int ic = 0; ic < in_channels; ++ic) {
//                    for (int kh = 0; kh < kernel_size; ++kh) {
//                        for (int kw = 0; kw < kernel_size; ++kw) {
//
//                            // 核心几何映射：将 3D/4D 坐标映射到 1D 连续物理内存索引
//                            int in_idx = ic * (in_h * in_w) + (oh + kh) * in_w + (ow + kw);
//                            int w_idx = oc * (in_channels * kernel_size * kernel_size) +
//                                ic * (kernel_size * kernel_size) +
//                                kh * kernel_size + kw;
//
//                            sum += input[in_idx] * weights[w_idx];
//                        }
//                    }
//                }
//                // 写入输出张量
//                int out_idx = oc * (out_h * out_w) + oh * out_w + ow;
//                output[out_idx] = sum;
//            }
//        }
//    }
//    return output;
//}
Tensor Conv2D::forward(const Tensor& input) {
    last_input = input; // 备份输入用于反向传播

    // 直接调用 CUDA 接口，将繁重的计算交给你的 RTX 4050！
    Tensor output = launch_conv2d_forward_cuda(
        input, weights, biases,
        in_channels, out_channels, kernel_size,
        in_h, in_w, out_h, out_w
    );

    return output;
}

Tensor Conv2D::backward(const Tensor& output_grad, float learning_rate) {
    Tensor input_grad(in_channels * in_h * in_w, 0.0f);

    // 基于多元微积分链式法则的反向传播
    // 遍历每一个输出梯度元素，逆向推导它对输入、权重和偏置的贡献
    for (int oc = 0; oc < out_channels; ++oc) {
        for (int oh = 0; oh < out_h; ++oh) {
            for (int ow = 0; ow < out_w; ++ow) {

                int out_idx = oc * (out_h * out_w) + oh * out_w + ow;
                float grad_out = output_grad[out_idx];

                // 1. 计算对偏置的梯度并即时更新 (Bias Gradient)
                biases[oc] -= learning_rate * grad_out;

                // 2. 计算对输入和权重的梯度
                for (int ic = 0; ic < in_channels; ++ic) {
                    for (int kh = 0; kh < kernel_size; ++kh) {
                        for (int kw = 0; kw < kernel_size; ++kw) {

                            int in_idx = ic * (in_h * in_w) + (oh + kh) * in_w + (ow + kw);
                            int w_idx = oc * (in_channels * kernel_size * kernel_size) +
                                ic * (kernel_size * kernel_size) +
                                kh * kernel_size + kw;

                            // 梯度回传至前一层：当前连线的权重 * 上游传下来的梯度
                            input_grad[in_idx] += weights[w_idx] * grad_out;

                            // 权重梯度更新：上游传下来的梯度 * 当时前向传播进入该连线的输入值
                            float grad_w = grad_out * last_input[in_idx];
                            weights[w_idx] -= learning_rate * grad_w;
                        }
                    }
                }

            }
        }
    }
    return input_grad;
}

void Conv2D::save_weights(std::ofstream& out) {
    out.write(reinterpret_cast<const char*>(weights.data()), weights.size() * sizeof(float));
    out.write(reinterpret_cast<const char*>(biases.data()), biases.size() * sizeof(float));
}

void Conv2D::load_weights(std::ifstream& in) {
    in.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(float));
    in.read(reinterpret_cast<char*>(biases.data()), biases.size() * sizeof(float));
}