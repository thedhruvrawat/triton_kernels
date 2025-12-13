import torch
import triton
import triton.language as tl

@triton.jit
def count_2d_array(input, output, N, M, K, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (block_start < M*N)
    x = tl.load(input + block_start, mask)
    y = tl.sum(x == K)
    tl.atomic_add(output, y)

def solve(input: torch.Tensor, output: torch.Tensor, N: int, M: int, K: int):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(M*N, BLOCK_SIZE),)
    
    count_2d_array[grid](
        input,
        output,
        N,
        M,
        K,
        BLOCK_SIZE
    )  