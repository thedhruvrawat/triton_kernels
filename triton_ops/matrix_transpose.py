import torch
import triton
import triton.language as tl

@triton.jit
def matrix_transpose_kernel(
    input_ptr, output_ptr,
    rows, cols,
    stride_ir, stride_ic,  
    stride_or, stride_oc,
    BLOCK_SIZE : tl.constexpr
):
    pid_m=tl.program_id(axis=0)
    pid_n=tl.program_id(axis=1)
    offs_m=pid_m*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)
    offs_n=pid_n*BLOCK_SIZE+tl.arange(0,BLOCK_SIZE)
    input_ptrs=input_ptr+offs_m[:,None]*stride_ir+offs_n[None,:]*stride_ic
    mask=(offs_m[:,None]<rows)&(offs_n[None,:]<cols)
    block=tl.load(input_ptrs,mask=mask,other=0)
    transport=tl.trans(block)
    output_ptrs=output_ptr+offs_n[:,None]*stride_or+offs_m[None,:]*stride_oc
    tl.store(output_ptrs,transport,mask=mask.T)

def solve(input: torch.Tensor, output: torch.Tensor, rows: int, cols: int):
    stride_ir, stride_ic = cols, 1  
    stride_or, stride_oc = rows, 1
    
    grid = lambda META: (triton.cdiv(rows, META['BLOCK_SIZE']), triton.cdiv(cols, META['BLOCK_SIZE']))
    matrix_transpose_kernel[grid](
        input, output,
        rows, cols,
        stride_ir, stride_ic,
        stride_or, stride_oc,
        BLOCK_SIZE=32
    ) 