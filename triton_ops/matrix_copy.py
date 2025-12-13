import torch
import triton
import triton.language as tl


@triton.jit
def matrix_copy(
    a_ptr, b_ptr, N,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N*N

    a_ptrs = a_ptr + offs
    b_ptrs = b_ptr + offs

    a = tl.load(a_ptrs, mask=mask)
    tl.store(b_ptrs, a, mask=mask) 

def solve(a: torch.Tensor, b: torch.Tensor, N: int):

    grid = lambda meta: (triton.cdiv(N*N, meta["BLOCK_SIZE"]), )

    matrix_copy[grid](a, b, N, BLOCK_SIZE=1024)

    return b
    