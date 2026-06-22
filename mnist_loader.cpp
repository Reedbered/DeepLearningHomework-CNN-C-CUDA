#include "mnist_loader.h"
#include <fstream>
#include <iostream>

uint32_t MNISTLoader::swap_endian(uint32_t val) {
    return ((val << 24) & 0xff000000) |
        ((val << 8) & 0x00ff0000) |
        ((val >> 8) & 0x0000ff00) |
        ((val >> 24) & 0x000000ff);
}

std::vector<Tensor> MNISTLoader::load_images(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Cannot open file: " << filename << std::endl;
        return {};
    }

    uint32_t magic_number = 0, num_images = 0, num_rows = 0, num_cols = 0;
    file.read((char*)&magic_number, sizeof(magic_number));
    magic_number = swap_endian(magic_number);

    file.read((char*)&num_images, sizeof(num_images));
    num_images = swap_endian(num_images);

    file.read((char*)&num_rows, sizeof(num_rows));
    num_rows = swap_endian(num_rows);

    file.read((char*)&num_cols, sizeof(num_cols));
    num_cols = swap_endian(num_cols);

    int image_size = num_rows * num_cols;
    std::vector<Tensor> images(num_images, Tensor(image_size));

    for (int i = 0; i < num_images; ++i) {
        for (int j = 0; j < image_size; ++j) {
            unsigned char pixel = 0;
            file.read((char*)&pixel, sizeof(pixel));
            images[i][j] = (float)pixel / 255.0f; // ¹éÒ»»¯
        }
    }
    return images;
}

std::vector<int> MNISTLoader::load_labels(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Cannot open file: " << filename << std::endl;
        return {};
    }

    uint32_t magic_number = 0, num_labels = 0;
    file.read((char*)&magic_number, sizeof(magic_number));
    file.read((char*)&num_labels, sizeof(num_labels));
    num_labels = swap_endian(num_labels);

    std::vector<int> labels(num_labels);
    for (int i = 0; i < num_labels; ++i) {
        unsigned char label = 0;
        file.read((char*)&label, sizeof(label));
        labels[i] = (int)label;
    }
    return labels;
}