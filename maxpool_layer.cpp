#include "maxpool_layer.h"
#include <limits>

MaxPool2D::MaxPool2D(int c, int h, int w, int p_size, int s)
    : channels(c), in_h(h), in_w(w), pool_size(p_size), stride(s) {

    // 标准下采样边界计算公式
    out_h = (in_h - pool_size) / stride + 1;
    out_w = (in_w - pool_size) / stride + 1;
}

Tensor MaxPool2D::forward(const Tensor& input) {
    Tensor output(channels * out_h * out_w, 0.0f);

    // 分配并重置索引缓存，大小与输出特征图完全一致
    max_indices.assign(channels * out_h * out_w, -1);

    for (int c = 0; c < channels; ++c) {
        for (int oh = 0; oh < out_h; ++oh) {
            for (int ow = 0; ow < out_w; ++ow) {

                // 将最大值初始化为浮点数的负无穷大
                float max_val = -std::numeric_limits<float>::infinity();
                int max_idx = -1;

                // 在局部 pool_size * pool_size 内部网格检索最大值
                for (int ph = 0; ph < pool_size; ++ph) {
                    for (int pw = 0; pw < pool_size; ++pw) {

                        int ih = oh * stride + ph;
                        int iw = ow * stride + pw;
                        int in_idx = c * (in_h * in_w) + ih * in_w + iw;

                        if (input[in_idx] > max_val) {
                            max_val = input[in_idx];
                            max_idx = in_idx; // 捕获该最大值在输入一维数组中的绝对物理索引
                        }
                    }
                }

                int out_idx = c * (out_h * out_w) + oh * out_w + ow;
                output[out_idx] = max_val;
                max_indices[out_idx] = max_idx; // 记忆锚点锁定
            }
        }
    }
    return output;
}

Tensor MaxPool2D::backward(const Tensor& output_grad, float learning_rate) {
    // 池化层没有可训练参数，不消耗 learning_rate
    Tensor input_grad(channels * in_h * in_w, 0.0f);

    // 最大池化的梯度传播属于“选择性路由”
    // 只有在前向传播贡献了最大值的那个像素点，才会100%承担由于它引起的上游误差梯度
    for (size_t i = 0; i < output_grad.size(); ++i) {
        int max_idx = max_indices[i];
        if (max_idx != -1) {
            // 使用 += 是为了兼容重叠池化 (Stride < PoolSize) 的严谨数学要求。
            // 当池化窗口有重叠时，一个输入点可能同时是多个窗口的最大值，其梯度应当累加。
            input_grad[max_idx] += output_grad[i];
        }
    }
    return input_grad;
}