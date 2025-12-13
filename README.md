# Triton ML Primitives

A comprehensive library of high-performance Machine Learning primitives written in Triton. This library exposes optimized GPU kernels for common operations ranging from basic arithmetic to complex attention mechanisms.

## Installation

Ensure you have PyTorch and Triton installed.

```bash
pip install torch triton
```
To use this library locally:

```bash
git clone https://github.com/thedhruvrawat/triton_kernels
cd triton_kernels
pip install -e .
```

## Usage

All kernels are exposed through the main package. The standard `solve()` functions from the source files have been aliased to descriptive names.

```python
import torch
import triton_ops

# Example: Using the Histogram Primitive
N = 1024
bins = 256
data = torch.randint(0, bins, (N,), device='cuda', dtype=torch.int32)
out = torch.zeros(bins, device='cuda', dtype=torch.int32)

# Run the kernel
triton_ops.histogram(data, out, N, bins)
```

## Available Primitives
### Linear Algebra
- `gemm`: General Matrix Multiplication
- `matmul`: Matrix Multiplication
- `dot_product`: Vector Dot Product
- `matrix_addition`, vector_addition
- `matrix_transpose`
- `sparse_mat_vec_multiplication`

### Neural Network Layers
- `convolution_1d`, `convolution_2d`
- `softmax`, `softmax_attention`
- `relu`, `leaky_relu`, `silu`, `swiglu`
- `mse` (Mean Squared Error)
- `cce` (Categorical Cross Entropy)

### Image Processing / Utilities
- `gaussian_blur`
- `histogram`
- `invert_color`
- `sorting`, `prefix_sum`
- `fnv1a_hash`