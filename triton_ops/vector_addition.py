import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SI': 256}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SI': 512}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_SI': 1024}, num_warps=8, num_stages=4),
        triton.Config({'BLOCK_SI': 2048}, num_warps=8, num_stages=5),
    ],
    key=['n_elements'],
)
@triton.jit
def vector_add_kernel(a, b, c, n_elements, BLOCK_SI: tl.constexpr):
    a = tl.multiple_of(a, 16)
    b = tl.multiple_of(b, 16)
    c = tl.multiple_of(c, 16)

    pid = tl.program_id(0)
    baseIdx = pid * BLOCK_SI
    offset = baseIdx + tl.arange(0, BLOCK_SI)
    mask = offset < n_elements
    a_ptr = a + offset
    b_ptr = b + offset
    x = tl.load(a_ptr, mask=mask)
    y = tl.load(b_ptr, mask=mask)
    output = x + y
    tl.store(c + offset, output, mask=mask)

def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, N: int):
    grid = lambda META: (triton.cdiv(N, META['BLOCK_SI']),)
    vector_add_kernel[grid](a, b, c, N)