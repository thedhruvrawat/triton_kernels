import torch
import triton
import triton.language as tl

@triton.jit
def sparse_mat_vec_mul(A_ptr, x_ptr, y_ptr, M, N, nnz, BLOCK_SIZE: tl.constexpr):
    pid_x = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)

    offsets = pid_y * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    A = tl.load(A_ptr + offsets + pid_x * N, mask=mask)
    x = tl.load(x_ptr + offsets, mask=mask)

    output = A * x
    sum = tl.sum(output)

    tl.atomic_add(y_ptr + pid_x, sum)

def solve(A: torch.Tensor, x: torch.Tensor, y: torch.Tensor, M: int, N: int, nnz: int):
    BLOCK_SIZE = 1024
    grid = (M, triton.cdiv(N, BLOCK_SIZE), )

    sparse_mat_vec_mul[grid](A, x, y, M, N, nnz, BLOCK_SIZE=BLOCK_SIZE)

