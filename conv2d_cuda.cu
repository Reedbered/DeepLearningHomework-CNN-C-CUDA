#include <cuda_runtime.h>
#include <device_launch_parameters.h> // VS IntelliSense 必备，识别 blockIdx 等变量
#include <vector>
#include <iostream>

// ==========================================
// 第一部分：在 GPU 上执行的核心计算函数 (Kernel)
// ==========================================
// __global__ 修饰符告诉编译器：这个函数由 CPU 调用，但在 GPU 上执行
__global__ void conv2d_forward_kernel(
    const float* input,
    const float* weights,
    const float* biases,
    float* output,
    int in_c, int out_c, int k_size, int in_h, int in_w, int out_h, int out_w) {

    // 1. 获取当前线程的全局一维索引
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 总输出元素个数
    int total_elements = out_c * out_h * out_w;

    // 越界保护：如果分配的线程数超过了实际要计算的像素点，直接退出
    if (idx >= total_elements) return;

    // 2. 坐标降维映射：将一维的 idx 逆向解析为对应的 (输出通道 oc, 输出行 oh, 输出列 ow)
    int ow = idx % out_w;
    int oh = (idx / out_w) % out_h;
    int oc = idx / (out_w * out_h);

    // 3. 提取初始偏置
    float sum = biases[oc];

    // 4. 执行局部的 3D 卷积运算 (遍历输入通道和卷积核窗口)
    for (int ic = 0; ic < in_c; ++ic) {
        for (int kh = 0; kh < k_size; ++kh) {
            for (int kw = 0; kw < k_size; ++kw) {
                // 计算在展平的一维数组中的绝对索引
                int in_idx = ic * (in_h * in_w) + (oh + kh) * in_w + (ow + kw);
                int w_idx = oc * (in_c * k_size * k_size) +
                    ic * (k_size * k_size) +
                    kh * k_size + kw;

                sum += input[in_idx] * weights[w_idx];
            }
        }
    }

    // 5. 将计算结果写回输出显存
    output[idx] = sum;
}

// ==========================================
// 第二部分：在 CPU 上执行的调度封装函数 (Host Wrapper)
// ==========================================
// extern "C" 非常关键！它告诉 C++ 编译器不要修改函数名，以便链接器能找到它
std::vector<float> launch_conv2d_forward_cuda(
    const std::vector<float>& host_input,
    const std::vector<float>& host_weights,
    const std::vector<float>& host_biases,
    int in_c, int out_c, int k_size, int in_h, int in_w, int out_h, int out_w) {

    // 1. 计算所需内存大小
    int total_input = in_c * in_h * in_w;
    int total_weights = out_c * in_c * k_size * k_size;
    int total_output = out_c * out_h * out_w;

    // 2. 定义显存(Device)指针
    float* d_input, * d_weights, * d_biases, * d_output;

    // 3. 在显卡上开辟空间 (类似于 C++ 的 malloc)
    cudaMalloc(&d_input, total_input * sizeof(float));
    cudaMalloc(&d_weights, total_weights * sizeof(float));
    cudaMalloc(&d_biases, out_c * sizeof(float));
    cudaMalloc(&d_output, total_output * sizeof(float));

    // 4. 将数据从 CPU 内存搬运到 GPU 显存 (Host -> Device)
    cudaMemcpy(d_input, host_input.data(), total_input * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_weights, host_weights.data(), total_weights * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_biases, host_biases.data(), out_c * sizeof(float), cudaMemcpyHostToDevice);

    // 5. 配置并行网格架构 (Grid & Block)
    // 每个 Block 分配 256 个线程 (这是显卡计算常用的一个甜点值)
    int threads_per_block = 256;
    // 计算需要的 Block 总数 (向上取整技巧)
    int blocks_per_grid = (total_output + threads_per_block - 1) / threads_per_block;

    // 6. 发射核函数 (Launch Kernel)
    // 此时，显卡上的数千个流处理器将被唤醒并同时开始计算
    conv2d_forward_kernel <<<blocks_per_grid, threads_per_block >>> (
        d_input, d_weights, d_biases, d_output,
        in_c, out_c, k_size, in_h, in_w, out_h, out_w
        );

    // 同步指令：强迫 CPU 等待 GPU 计算彻底完成
    cudaDeviceSynchronize();

    // 7. 将计算好的结果从 GPU 显存搬回 CPU 内存 (Device -> Host)
    std::vector<float> host_output(total_output);
    cudaMemcpy(host_output.data(), d_output, total_output * sizeof(float), cudaMemcpyDeviceToHost);

    // 8. 释放显卡内存，防止内存泄漏 (非常重要！)
    cudaFree(d_input);
    cudaFree(d_weights);
    cudaFree(d_biases);
    cudaFree(d_output);

    return host_output;
}
