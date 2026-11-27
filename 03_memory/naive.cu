#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void transpose_kernel(
    float *matrix,
    float *output,
    const int rows,
    const int cols)
{
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;

    if (row < rows && col < cols)
    {
        output[col * rows + row] = matrix[row * cols + col];
    }

}

torch::Tensor transpose(torch::Tensor input)
{

    int rows = input.size(0);
    int cols = input.size(1);

    dim3 threads(16, 16);
    dim3 blocks(
        (cols + threads.x - 1) / threads.x,
        (rows + threads.y - 1) / threads.y);

    auto output = torch::empty(
        {cols, rows},
        input.options());

    transpose_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        rows,
        cols);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("transpose", &transpose, "Naive transpose (CUDA)");
}