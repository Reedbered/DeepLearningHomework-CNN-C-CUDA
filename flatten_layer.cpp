#include "flatten_layer.h"

Tensor Flatten::forward(const Tensor& input) {
    // 在当前的底层设计中，Tensor 已经是一维的 std::vector<float>。
    // 我们不需要移动内存或重构数据，直接将输入“透传”即可。
    // 在全连接层眼中，这已经是一个完美的一维向量了。
    return input;
}

Tensor Flatten::backward(const Tensor& output_grad, float learning_rate) {
    // 展平层没有权重，因此不需要使用 learning_rate 更新参数。
    // 它的任务仅仅是做一个尽职尽责的“快递员”，把输出端的梯度原封不动地交还给上一层。
    return output_grad;
}