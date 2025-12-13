import torch
import triton
import triton.language as tl

@triton.jit
def swiglu(
    input, output, N, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < N //2

    ptr_x1 = input + offset
    ptr_x2 = input + N // 2 + offset

    x1 = tl.load(ptr_x1, mask=mask, other=0.)
    x2 = tl.load(ptr_x2, mask=mask, other=0.)    

    swiglu = x1 * x2 / (1 + tl.exp(-x1))

    out_ptr = output + offset
    tl.store(out_ptr, swiglu, mask=mask)

def solve(input: torch.Tensor, output: torch.Tensor, N: int):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N // 2, BLOCK_SIZE),)
    swiglu[grid](
        input, output, N, BLOCK_SIZE=BLOCK_SIZE
    )
