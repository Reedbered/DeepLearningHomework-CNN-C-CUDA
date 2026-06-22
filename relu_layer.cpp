#include "relu_layer.h"

Tensor ReLU::forward(const Tensor& input) {
    last_input = input;
    Tensor output = input;
    for (float& val : output) {
        if (val < 0) val = 0.0f;
    }
    return output;
}

Tensor ReLU::backward(const Tensor& output_grad, float learning_rate) {
    Tensor input_grad = output_grad;
    for (size_t i = 0; i < input_grad.size(); ++i) {
        if (last_input[i] <= 0) {
            input_grad[i] = 0.0f;
        }
    }
    return input_grad;
}