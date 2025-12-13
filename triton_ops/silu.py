import torch
import triton
import triton.language as tl

@triton.jit
def silu_kernel(input, output, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    range = tl.arange(0, BLOCK_SIZE) + start
    mask = range < n_elements
    x = tl.load(input + range, mask, other=0)
    y = x / (1 + tl.exp(-x))
    tl.store(output + range, y, mask)

def solve(input: torch.Tensor, output: torch.Tensor, N: int):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    silu_kernel[grid](input, output, N, BLOCK_SIZE)
