import torch
import triton
import triton.language as tl

@triton.jit
def invert_kernel(
    image,
    width, height,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE * 4
    offsets = block_start + tl.arange(0, BLOCK_SIZE * 4)
    mask = offsets < width * height * 4
    mask_alpha = (offsets + 1) % 4 != 0
    mask = mask & mask_alpha
    a = tl.load(image + offsets, mask=mask)
    a = 255 - a
    tl.store(image + offsets, a, mask=mask)

def solve(image: torch.Tensor, width: int, height: int):
    BLOCK_SIZE = 1024
    n_pixels = width * height
    grid = (triton.cdiv(n_pixels, BLOCK_SIZE),)  
    invert_kernel[grid](
        image,
        width, height,
        BLOCK_SIZE
    ) 