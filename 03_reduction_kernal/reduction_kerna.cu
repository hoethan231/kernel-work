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

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            data[tid] += data[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        output[blockIdx.x] = data[0];
    }
}