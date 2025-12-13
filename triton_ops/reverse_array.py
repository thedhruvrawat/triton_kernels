import torch
import triton
import triton.language as tl

@triton.jit
def reverse_kernel(
    input,
    N,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    left_off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    right_off = N - 1 - left_off

    left = tl.load(input + left_off, left_off < N // 2)
    right = tl.load(input + right_off, left_off < N // 2)

    tl.store(input + left_off, right, left_off < N // 2)
    tl.store(input + right_off, left, left_off < N // 2)

def solve(input: torch.Tensor, N: int):
    BLOCK_SIZE = 1024
    n_blocks = triton.cdiv(N // 2, BLOCK_SIZE)
    grid = (n_blocks,)
    
    reverse_kernel[grid](
        input,
        N,
        BLOCK_SIZE
    ) 