#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define TILE_DIM 32

__global__ void transpose_kernel(
    const float *input,
    float *output,
    const int rows,
    const int cols)
{

    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;
    
    if (x < cols && y < rows) {
        tile[threadIdx.y][threadIdx.x] = input[y * cols + x];
    }
    
    __syncthreads();
    
    int out_row = blockIdx.x * blockDim.x + threadIdx.y;
    int out_col = blockIdx.y * blockDim.y + threadIdx.x;
    
    if (out_row < cols && out_col < rows) {
        output[out_row * rows + out_col] = tile[threadIdx.x][threadIdx.y];
    }

}

torch::Tensor transpose(torch::Tensor input)
{

    int rows = input.size(0);
    int cols = input.size(1);

    dim3 threads(32, 32);
    dim3 blocks(
        (cols + TILE_DIM - 1) / TILE_DIM,
        (rows + TILE_DIM - 1) / TILE_DIM);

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