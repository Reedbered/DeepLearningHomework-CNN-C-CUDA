#include "fc_layer.h"
#include <cmath>
#include <random>

FullyConnected::FullyConnected(int in_size, int out_size)
    : input_size(in_size), output_size(out_size) {

    // Xavier 初始化
    float scale = std::sqrt(2.0f / (in_size + out_size));
    std::default_random_engine generator(42); // 固定随机种子方便复现
    std::normal_distribution<float> distribution(0.0, scale);

    weights.resize(out_size * in_size);
    biases.resize(out_size, 0.0f);
    for (float& w : weights) w = distribution(generator);
}

Tensor FullyConnected::forward(const Tensor& input) {
    last_input = input;
    Tensor output(output_size, 0.0f);
    for (int i = 0; i < output_size; ++i) {
        float sum = biases[i];
        for (int j = 0; j < input_size; ++j) {
            sum += weights[i * input_size + j] * input[j];
        }
        output[i] = sum;
    }
    return output;
}

Tensor FullyConnected::backward(const Tensor& output_grad, float learning_rate) {
    Tensor input_grad(input_size, 0.0f);

    // 1. 计算对输入的梯度
    for (int j = 0; j < input_size; ++j) {
        for (int i = 0; i < output_size; ++i) {
            input_grad[j] += weights[i * input_size + j] * output_grad[i];
        }
    }

    // 2. 更新权重和偏置
    for (int i = 0; i < output_size; ++i) {
        for (int j = 0; j < input_size; ++j) {
            float grad_w = output_grad[i] * last_input[j];
            weights[i * input_size + j] -= learning_rate * grad_w;
        }
        biases[i] -= learning_rate * output_grad[i];
    }
    return input_grad;
}

// 保存权重到二进制文件
void FullyConnected::save_weights(std::ofstream& out) {
    // 写入 weights 数组
    out.write(reinterpret_cast<const char*>(weights.data()), weights.size() * sizeof(float));
    // 写入 biases 数组
    out.write(reinterpret_cast<const char*>(biases.data()), biases.size() * sizeof(float));
}

// 从二进制文件读取权重
void FullyConnected::load_weights(std::ifstream& in) {
    // 读取 weights 数组
    in.read(reinterpret_cast<char*>(weights.data()), weights.size() * sizeof(float));
    // 读取 biases 数组
    in.read(reinterpret_cast<char*>(biases.data()), biases.size() * sizeof(float));
}