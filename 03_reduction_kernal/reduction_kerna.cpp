#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

const int ELEMENTS = 4;

__global__ void reduce_kernel(
    const float *input,
    float *output,
    int n)
{
    __shared__ float data[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x * ELEMENTS + threadIdx.x;

    float sum = 0.0f;
    for (int j = 0; j < ELEMENTS; j++)
    {
        int idx = i + j * blockDim.x;
        if (idx < n)
        {
            sum += input[idx];
        }
    }
    data[tid] = sum;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 32; stride /= 2)
    {
        if (tid < stride)
        {
            data[tid] += data[tid + stride];
        }
        __syncthreads();
    }

    float x;
    if (tid < 32)
    {
        x = data[tid] + data[tid + 32];

        for (int stride = 16; stride > 0; stride /= 2)
        {
            x += __shfl_down_sync(0xffffffff, x, stride);
        }
    }

    if (tid == 0)
    {
        output[blockIdx.x] = x;
    }
}

torch::Tensor reduce_cuda(torch::Tensor input)
{
    int n = input.numel();

    int threads = 256;

    int blocks = (n + (threads * ELEMENTS) - 1) / (threads * ELEMENTS);

    auto output = torch::empty(
        {blocks},
        input.options());

    reduce_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        n);

    return output;
}