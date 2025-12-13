import torch
import triton
import triton.language as tl

@triton.jit
def matrix_add_kernel(a, b, c, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis = 0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a_t = tl.load(a + offset, mask = offset < n_elements)
    b_t = tl.load(b + offset, mask = offset < n_elements)
    output = a_t + b_t
    tl.store(c + offset, output, mask = offset < n_elements)
   
def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, N: int):    
    BLOCK_SIZE = 1024
    n_elements = N * N
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    matrix_add_kernel[grid](a, b, c, n_elements, BLOCK_SIZE)