import torch
import triton
import triton.language as tl


@triton.jit
def mse_kernel(predictions_ptr, targets_ptr, mse_ptr,
               N,
               BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    predictions = tl.load(predictions_ptr + offsets, mask=mask)
    targets = tl.load(targets_ptr + offsets, mask=mask)

    error = predictions - targets
    squared_error = error * error

    mse = tl.sum(squared_error) / N

    if mse > 0:
        tl.atomic_add(mse_ptr, mse)
    
def solve(predictions: torch.Tensor, targets: torch.Tensor, mse: torch.Tensor, N: int):
    BLOCK_SIZE = 512
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    mse_kernel[grid](predictions, targets, mse, N, BLOCK_SIZE, num_warps=4)
