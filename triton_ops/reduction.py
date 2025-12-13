import torch
import triton
import triton.language as tl

@triton.jit
def reduction(input, output, N, block_size: tl.constexpr):
    pid = tl.program_id(axis=0)
    offset = pid * block_size + tl.arange(0, block_size)
    mask = offset < N
    data = tl.load(input + offset, mask)
    result = tl.sum(data)
    tl.atomic_add(output, result)

def solve(input: torch.Tensor, output: torch.Tensor, N: int):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    reduction[grid](input, output, N, block_size=BLOCK_SIZE)