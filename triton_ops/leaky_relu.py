import torch
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(
    input,
    output,
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    pid=tl.program_id(axis=0)

    block_start=pid*BLOCK_SIZE
    offsets=block_start + tl.arange(0,BLOCK_SIZE)

    mask = offsets < n_elements
    x=tl.load(input + offsets,mask=mask)
    alpha=0.01
    y=tl.where(x >0,x,alpha*x)
    tl.store(offsets + output,y,mask=mask)

def solve(input: torch.Tensor, output: torch.Tensor, N: int):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    leaky_relu_kernel[grid](
        input,
        output,
        N,
        BLOCK_SIZE
    )