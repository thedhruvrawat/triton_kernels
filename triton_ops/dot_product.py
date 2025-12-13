import torch
import triton
import triton.language as tl

@triton.jit
def dot_kernel(a_ptr, b_ptr, result_ptr, 
            BLOCK_SIZE: tl.constexpr, n: tl.constexpr):

    pid = tl.program_id(axis=0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask = offsets < n

    a_values = tl.load(a_ptr + offsets, mask=mask)
    b_values = tl.load(b_ptr + offsets, mask=mask)

    prod = tl.sum(a_values * b_values)

    tl.atomic_add(result_ptr, prod, sem="relaxed")

def solve(a: torch.Tensor, b: torch.Tensor, result: torch.Tensor, n: int):

    BLOCK_SIZE = 1024

    grid = (triton.cdiv(n, BLOCK_SIZE), )

    dot_kernel[grid](a, b, result, BLOCK_SIZE, n)
    
