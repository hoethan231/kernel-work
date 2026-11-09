#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void vector_add_kernel(
    const float *a,
    const float *b,
    float *out,
    int n)
{

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        out[i] = a[i] + b[i];
    }
}

torch::Tensor vector_add_cuda(torch::Tensor a, torch::Tensor b)
{

    int N = a.numel();

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    auto out = torch::empty_like(a);

    vector_add_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        N);

    return out;
}