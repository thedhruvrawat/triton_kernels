import torch
import triton
import triton.language as tl


@triton.jit
def matrix_multiplication_kernel(
    a, b, c, 
    M, N, K,
    stride_am, stride_ak, 
    stride_bk, stride_bn, 
    stride_cm, stride_cn,
    BLOCK_SIZE: tl.constexpr,
    TILE_K: tl.constexpr
):

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    row_start = pid_m * BLOCK_SIZE
    col_start = pid_n * BLOCK_SIZE

    m_offsets = row_start + tl.arange(0, BLOCK_SIZE)
    n_offsets = col_start + tl.arange(0, BLOCK_SIZE)
    
    output = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    
    for k in range(0, K, TILE_K):
        k_offsets = k + tl.arange(0, TILE_K)
        
        a_ptrs = a + m_offsets[:, None] * stride_am + k_offsets[None, :] * stride_ak
        b_ptrs = b + k_offsets[:, None] * stride_bk + n_offsets[None, :] * stride_bn
        
        reg_a = tl.load(a_ptrs, mask=(m_offsets[:, None] < M) & (k_offsets[None, :] < K), other=0.0)
        reg_b = tl.load(b_ptrs, mask=(k_offsets[:, None] < K) & (n_offsets[None, :] < N), other=0.0)
        
        output += tl.dot(reg_a, reg_b)

    c_ptrs = c + m_offsets[:, None] * stride_cm + n_offsets[None, :] * stride_cn
    tl.store(c_ptrs, output, mask=(m_offsets[:, None] < M) & (n_offsets[None, :] < N))

    
def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, M: int, N: int, K: int):
    tmp = N 
    N = K
    K = tmp 

    stride_am, stride_ak = K, 1 
    stride_bk, stride_bn = N, 1  
    stride_cm, stride_cn = N, 1

    BLOCK_SIZE = 64
    TILE_K = 16
    grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
    

    matrix_multiplication_kernel[grid](
        a, b, c,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_SIZE,
        TILE_K
    )
