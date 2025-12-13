import torch
import triton
import triton.language as tl


@triton.jit
def pre_sum_kernel(
        data_ptr,
        sum_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < n_elements
    data = tl.load(off + data_ptr, mask=mask)
    tl.store(sum_ptr + pid, tl.sum(data))

@triton.jit
def prefix_sum_kernel(
        data_ptr,
        output_ptr,
        sum_ptr,
        n_elements,
        num_blocks,
        BLOCK_SIZE: tl.constexpr,
        N_POW: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < n_elements
    data = tl.load(off + data_ptr, mask=mask)
    data = tl.cumsum(data)
    off_sum = tl.arange(0, N_POW)
    mask_s = off_sum < pid
    sums = tl.load(off_sum + sum_ptr, mask=mask_s)
    data += tl.sum(sums)
    tl.store(output_ptr + off, data, mask=mask)

def solve(data_ptr: torch.Tensor, output_ptr: torch.Tensor, n: int):
    BLOCK_SIZE = 4096 * 4
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    sums = torch.zeros(grid, dtype=torch.float32, device='cuda')
    pre_sum_kernel[grid](
        data_ptr,
        sums,
        n,
        BLOCK_SIZE
    )
    n_pow2 = triton.next_power_of_2(grid[0])
    prefix_sum_kernel[grid](data_ptr, output_ptr, sums, n, grid[0], BLOCK_SIZE, n_pow2)