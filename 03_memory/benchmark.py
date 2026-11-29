import torch
from torch.utils.cpp_extension import load
import matplotlib.pyplot as plt

def benchmark(func, *args, rep=100):
    for _ in range(8):
        func(*args)
    
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    torch.cuda.synchronize()
    
    start.record()
    for _ in range(rep):
        func(*args)
    end.record()

    torch.cuda.synchronize()
    return start.elapsed_time(end) / rep

def plot_lines(x, series, xlabel, ylabel, log2_x=False):
    plt.figure()
    for label, values in series.items():
        plt.plot(x, values, label=label)
    if log2_x:
        plt.xscale("log", base=2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.savefig("transpose_benchmark.png", dpi=150, bbox_inches="tight")
    plt.close()

naive_transpose = load(
    name="naive_transpose",
    sources=["naive.cu"],
    extra_cuda_cflags=["-O3"],
    verbose=True
)

tiled_transpose = load(
    name="tiled_transpose",
    sources=["tile.cu"],
    extra_cuda_cflags=["-O3"],
    verbose=True)

padded_transpose = load(
    name="padded_transpose",
    sources=["padded_tile.cu"],
    extra_cuda_cflags=["-O3"],
    verbose=True
)

IMPLEMENTATIONS = {
    "naive": naive_transpose.transpose,
    "tiled": tiled_transpose.transpose,
    "padded": padded_transpose.transpose,
    "pytorch": lambda x: x.T.contiguous()
}

x = torch.arange(
    1024 * 1024,
    dtype=torch.float32,
    device='cuda'
).reshape(1024, 1024)

expected = x.T.contiguous()
for name, func in IMPLEMENTATIONS.items():
    output = func(x)
    assert torch.allclose(output, expected)
print("Correctness check passed")


N = [256, 512, 1024, 2048, 4096, 8192]
times = {name: [] for name in IMPLEMENTATIONS}

for n in N:
    x = torch.randn(
        (n, n),
        dtype=torch.float32,
        device='cuda'
    )
    for name, imp in IMPLEMENTATIONS.items():
        times[name].append(benchmark(imp, x))
        
plot_lines(N, times, xlabel="size", ylabel="latency (ms)", log2_x=True)