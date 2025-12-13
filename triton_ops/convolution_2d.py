import torch
import triton
import triton.language as tl

@triton.jit
def conv2d_kernel(
    input, kernel, output,
    input_rows, input_cols,
    kernel_rows, kernel_cols,
    BLOCK_SIZE_ROW: tl.constexpr, BLOCK_SIZE_COL: tl.constexpr,
    KERNEL_BLOCK_ROW: tl.constexpr, KERNEL_BLOCK_COL: tl.constexpr,
):  
    roffsets = tl.program_id(0) * BLOCK_SIZE_ROW + tl.arange(0, BLOCK_SIZE_ROW)
    coffsets = tl.program_id(1) * BLOCK_SIZE_COL + tl.arange(0, BLOCK_SIZE_COL)
    block_offsets = roffsets[:,None] * input_cols + coffsets[None,:]
    x_out = tl.zeros((BLOCK_SIZE_ROW, BLOCK_SIZE_COL), dtype=tl.float32)
    block_mask = (roffsets < input_rows - kernel_rows + 1)[:,None] & (coffsets < input_cols - kernel_cols + 1)[None,:]

    for kernel_start_row in tl.range(0, kernel_rows, KERNEL_BLOCK_ROW):
        kernel_row_offsets = kernel_start_row + tl.arange(0, KERNEL_BLOCK_ROW)[None, None, :, None]
        for kernel_start_col in tl.range(0, kernel_cols, KERNEL_BLOCK_COL):
            kernel_col_offsets = kernel_start_col + tl.arange(0, KERNEL_BLOCK_COL)[None, None, None, :]
            kernel_mask = (kernel_row_offsets<kernel_rows)&(kernel_col_offsets<kernel_cols)
            kernel_tile = tl.load(kernel + 
                kernel_row_offsets * kernel_cols + kernel_col_offsets, 
                mask=kernel_mask, other=0.0, cache_modifier='.cg')
            input_offset = block_offsets[:,:,None,None] + kernel_row_offsets * input_cols + kernel_col_offsets
            x_in = tl.load(input + input_offset, mask=block_mask[:,:,None,None] & kernel_mask, other=0.0, cache_modifier='.ca')
            tmp = tl.sum(x_in * kernel_tile, axis=-1)
            tmp = tl.sum(tmp, axis=-1)
            x_out += tmp
    
    tl.store(output + roffsets[:,None] * (input_cols - kernel_cols + 1) + coffsets[None,:], x_out, mask=block_mask)

def solve(input: torch.Tensor, kernel: torch.Tensor, output: torch.Tensor, 
    input_rows: int, input_cols: int, 
    kernel_rows: int, kernel_cols: int):

    BLOCK_SIZE_ROW = 32
    BLOCK_SIZE_COL = 32

    KERNEL_BLOCK_ROW = 1
    KERNEL_BLOCK_COL = 1

    grid = (
        triton.cdiv(input_rows - kernel_rows + 1, BLOCK_SIZE_ROW),
        triton.cdiv(input_cols - kernel_cols + 1, BLOCK_SIZE_COL),
    )

    conv2d_kernel[grid](
        input, kernel, output,
        input_rows, input_cols,
        kernel_rows, kernel_cols,
        BLOCK_SIZE_ROW, BLOCK_SIZE_COL,
        KERNEL_BLOCK_ROW, KERNEL_BLOCK_COL,
        num_warps=4, num_stages=2
    )

