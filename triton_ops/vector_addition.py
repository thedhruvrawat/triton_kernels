import torch
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(a, b, c, n_elements, BLOCK_SI: tl.constexpr):
    pid = tl.program_id(0)
    baseIdx = pid*BLOCK_SI
    offset = baseIdx + tl.arange(0, BLOCK_SI)
    mask = offset < n_elements
    a_ptr = a+offset
    b_ptr = b+offset
    x = tl.load(a_ptr, mask=mask)
    y = tl.load(b_ptr, mask=mask)
    output = x+y
    tl.store(c+offset, output, mask=mask)

def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, N: int):    
    BLOCK_SIZE = 128
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    vector_add_kernel[grid](a, b, c, N, BLOCK_SIZE)
