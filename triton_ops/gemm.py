import triton
import triton.language as tl

@triton.jit
def gemm_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    alpha, beta,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr
):
    a_ptr = a_ptr.to(tl.pointer_type(tl.float16))
    b_ptr = b_ptr.to(tl.pointer_type(tl.float16))
    c_ptr = c_ptr.to(tl.pointer_type(tl.float16))
    
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    
    mask_m = offs_m < M
    mask_n = offs_n < N
    
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    
    for k in range(0, K, BLOCK_SIZE_K):
        offs_k = k + tl.arange(0, BLOCK_SIZE_K)
        mask_k = offs_k < K
        
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        a_mask = mask_m[:, None] & mask_k[None, :]
        a_values = tl.load(a_ptrs, mask=a_mask, other=0.0)
        a_values_f32 = tl.cast(a_values, tl.float32)
        
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
        b_mask = mask_k[:, None] & mask_n[None, :]
        b_values = tl.load(b_ptrs, mask=b_mask, other=0.0)
        b_values_f32 = tl.cast(b_values, tl.float32)
        
        acc += tl.dot(a_values_f32, b_values_f32, input_precision="ieee")
    
    c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    c_mask = mask_m[:, None] & mask_n[None, :]
    
    c_values = tl.load(c_ptrs, mask=c_mask, other=0.0)
    c_values_f32 = tl.cast(c_values, tl.float32)
    
    acc_f16 = tl.cast(acc, tl.float16)
    acc_f32_again = tl.cast(acc_f16, tl.float32)
    
    result = alpha * acc_f32_again + beta * c_values_f32
    
    result_f16 = tl.cast(result, tl.float16)
    
    tl.store(c_ptrs, result_f16, mask=c_mask)

@triton.jit
def no_op_kernel(
    c_ptr, M, N, stride_cm, stride_cn
):
    c_ptr = c_ptr.to(tl.pointer_type(tl.float16))
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    
    offs_m = pid_m * 16 + tl.arange(0, 16)
    offs_n = pid_n * 16 + tl.arange(0, 16)
    
    mask_m = offs_m < M
    mask_n = offs_n < N

def solve(a_ptr: int, b_ptr: int, c_ptr: int, M: int, N: int, K: int, alpha: float, beta: float):
    if alpha == 0.0 and beta == 1.0:
        BLOCK_SIZE = 16
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        no_op_kernel[grid](c_ptr, M, N, N, 1)
        return

    stride_am, stride_ak = K, 1
    stride_bk, stride_bn = N, 1
    stride_cm, stride_cn = N, 1

    BLOCK_SIZE_M = 16
    BLOCK_SIZE_N = 16
    BLOCK_SIZE_K = 16
    
    grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
    
    gemm_kernel[grid](
        a_ptr, b_ptr, c_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        alpha, beta,
        BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K
    )
