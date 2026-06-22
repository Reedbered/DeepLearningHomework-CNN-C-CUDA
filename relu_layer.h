#pragma once
#include "layer.h"

class ReLU : public Layer {
private:
    Tensor last_input;
public:
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& output_grad, float learning_rate) override;
};
