#pragma once
#include "layer.h"

class FullyConnected : public Layer {
private:
    int input_size;
    int output_size;
    Tensor weights;
    Tensor biases;
    Tensor last_input;

public:
    FullyConnected(int in_size, int out_size);
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& output_grad, float learning_rate) override;
    void save_weights(std::ofstream& out) override;
    void load_weights(std::ifstream& in) override;
};
