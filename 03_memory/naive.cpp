#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void transpose_kernel(
    float *matrix,
    float *output,
    const int n)
{
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;

    int cols = n / blockDim.x;
    int rows = n / blockDim.y;

    float val = 0.0f;
    if (row < rows && col < cols)
    {
        val = matrix[col * rows + row];
    }

    output[row * cols + col] = val;
}

torch::Tensor transpose(torch::Tensor input)
{

    int n = input.numel();
    dim3 threads(16, 16);
    dim3 blocks(
        (threads.x + 15) / 16,
        (threads.y + 15) / 16);

    auto output = torch::empty(
        {blocks},
        input.options());

    transpose_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        n);

    return output;
}
