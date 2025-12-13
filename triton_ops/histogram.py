import torch
import triton
import triton.language as tl

@triton.jit
def hist_kernel(
    in_ptr,
    hist_ptr,
    N,
    n_bins,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_BIN: tl.constexpr,
):
    pid = tl.program_id(0)
    off = tl.arange(0, BLOCK_SIZE) + pid * BLOCK_SIZE
    msk = off < N

    data = tl.load(in_ptr + off, mask=msk)
    hist = tl.histogram(data, BLOCK_BIN, mask=msk)

    out_off = tl.arange(0, BLOCK_BIN)
    out_msk = out_off < n_bins
    tl.atomic_add(hist_ptr + out_off, hist, mask=out_msk & (hist > 0))

def solve(input: torch.Tensor, histogram: torch.Tensor, N: int, num_bins: int):
    BLOCK_SIZE = 4096
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    hist_kernel[grid](input, histogram, N, num_bins, BLOCK_SIZE, triton.next_power_of_2(num_bins))

