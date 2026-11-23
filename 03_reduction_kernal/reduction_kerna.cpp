#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void reduce_kernel(
    const float *input,
    float *output,
    int n)
{
    __shared__ float data[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n)
    {
        data[tid] = input[i];
    }
    else
    {
        data[tid] = 0;
    }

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

    int blocks = (n + threads - 1) / threads;

    auto output = torch::empty(
        {blocks},
        input.options());

    reduce_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        n);

    return output;
}