import torch
import triton
import triton.language as tl

@triton.jit
def conv1d_kernel(
    input, kernel, output,
    input_size, kernel_size,
    BLOCK_SIZE: tl.constexpr
):
    tl.static_assert(BLOCK_SIZE % 4 == 0)
    pid = tl.program_id(0)
    tl.assume(pid >= 0)

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_out = offs < (input_size - kernel_size + 1)

    input_ptrs = input + offs
    output_ptrs = output + offs
    tl.multiple_of(offs, BLOCK_SIZE)
    tl.max_contiguous(offs, BLOCK_SIZE)

    res = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k in range(kernel_size):
        mask_in = (offs + k) < input_size
        data = tl.load(input_ptrs + k, mask = mask_in, other=0.0)
        w = tl.load(kernel + k)
        res += data * w
    tl.store(output_ptrs, res, mask=mask_out)

def solve(input: torch.Tensor, kernel: torch.Tensor, output: torch.Tensor, input_size: int, kernel_size: int):
    BLOCK_SIZE = 2048
    n_blocks = triton.cdiv(input_size - kernel_size + 1, BLOCK_SIZE)
    grid = (n_blocks,)
    
    conv1d_kernel[grid](
        input, kernel, output,
        input_size, kernel_size,
        BLOCK_SIZE
    )