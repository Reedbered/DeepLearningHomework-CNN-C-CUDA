#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream> // 处理模型保存
#include "layer.h"
#include "fc_layer.h"
#include "conv_layer.h"
#include "maxpool_layer.h"
#include "relu_layer.h"
#include "flatten_layer.h"
#include "mnist_loader.h"

// 辅助函数：计算 Softmax 概率 (保持不变)
Tensor softmax(const Tensor& logits) {
    Tensor probs(logits.size());
    float max_val = *std::max_element(logits.begin(), logits.end());
    float sum = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - max_val);
        sum += probs[i];
    }
    for (size_t i = 0; i < probs.size(); ++i) {
        probs[i] /= sum;
    }
    return probs;
}

// 辅助函数：构建网络结构
std::vector<Layer*> build_network() {
    std::vector<Layer*> network;

    // 1. 输入: 1个通道，28x28。卷积核 3x3，输出 8个通道。
    // 输出形状: 8 x 26 x 26  (因为 28 - 3 + 1 = 26)
    network.push_back(new Conv2D(1, 8, 3, 28, 28));
    network.push_back(new ReLU());

    // 2. 最大池化层 (假设你实现了 2x2 步长 2)
    // 输出形状: 8 x 13 x 13
    network.push_back(new MaxPool2D(8, 26, 26, 2, 2));

    // 3. 展平层 (将 8 x 13 x 13 展开)
    // 展平后的向量长度: 8 * 13 * 13 = 1352
    network.push_back(new Flatten());

    // 4. 全连接层分类器
    network.push_back(new FullyConnected(1352, 64));
    network.push_back(new ReLU());
    network.push_back(new FullyConnected(64, 10)); // 最终 10 分类

    return network;
}

int main() {
    std::cout << "========== 阶段一：训练与保存 ==========" << std::endl;
    std::vector<Tensor> x_train = MNISTLoader::load_images("train-images-idx3-ubyte");
    std::vector<int> y_train = MNISTLoader::load_labels("train-labels-idx1-ubyte");

    if (x_train.empty() || y_train.empty()) {
        std::cout << "Failed to load train data!" << std::endl; return -1;
    }

    std::vector<Layer*> train_network = build_network();
    int epochs = 3;
    float learning_rate = 0.01f;

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float total_loss = 0.0f;
        int correct = 0;
        for (size_t i = 0; i < x_train.size(); ++i) {
            Tensor current = x_train[i];
            for (Layer* layer : train_network) current = layer->forward(current);
            Tensor probs = softmax(current);

            int predicted = 0; float max_prob = probs[0];
            for (int c = 1; c < 10; ++c) { if (probs[c] > max_prob) { max_prob = probs[c]; predicted = c; } }
            if (predicted == y_train[i]) correct++;

            total_loss += -std::log(probs[y_train[i]] + 1e-8f);
            Tensor output_grad = probs;
            output_grad[y_train[i]] -= 1.0f;
            for (int j = train_network.size() - 1; j >= 0; --j) {
                output_grad = train_network[j]->backward(output_grad, learning_rate);
            }
        }
        std::cout << "Epoch " << epoch + 1 << " | Train Acc: " << (float)correct / x_train.size() * 100.0f << "%" << std::endl;
    }

    // --- 核心逻辑：固化权重到硬盘 ---
    std::cout << "\n正在导出模型权重到 mnist_model.bin ..." << std::endl;
    std::ofstream out_file("mnist_model.bin", std::ios::binary);
    for (Layer* layer : train_network) layer->save_weights(out_file);
    out_file.close();
    std::cout << "模型保存成功！" << std::endl;

    // 释放训练网络内存，模拟程序重启
    for (Layer* layer : train_network) delete layer;


    std::cout << "\n========== 阶段二：推理与测试 ==========" << std::endl;
    std::cout << "Loading Test Data..." << std::endl;
    std::vector<Tensor> x_test = MNISTLoader::load_images("t10k-images-idx3-ubyte");
    std::vector<int> y_test = MNISTLoader::load_labels("t10k-labels-idx1-ubyte");

    if (x_test.empty() || y_test.empty()) {
        std::cout << "Failed to load test data! 请确保下载了 t10k 文件。" << std::endl; return -1;
    }

    // 1. 重建一个“失忆”的全新网络
    std::vector<Layer*> test_network = build_network();

    // 2. 从硬盘注入灵魂 (加载权重)
    std::cout << "加载模型..." << std::endl;
    std::ifstream in_file("mnist_model.bin", std::ios::binary);
    for (Layer* layer : test_network) layer->load_weights(in_file);
    in_file.close();

    // 3. 闭卷考试 (前向传播)
    int test_correct = 0;
    for (size_t i = 0; i < x_test.size(); ++i) {
        Tensor current = x_test[i];
        // 只有 forward，没有 backward！
        for (Layer* layer : test_network) current = layer->forward(current);

        Tensor probs = softmax(current);
        int predicted = 0; float max_prob = probs[0];
        for (int c = 1; c < 10; ++c) { if (probs[c] > max_prob) { max_prob = probs[c]; predicted = c; } }
        if (predicted == y_test[i]) test_correct++;
    }

    std::cout << "Test Accuracy: " << (float)test_correct / x_test.size() * 100.0f << "%" << std::endl;

    for (Layer* layer : test_network) delete layer;
    return 0;
}