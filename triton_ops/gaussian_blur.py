import triton
import triton.language as tl

@triton.jit
def gaussian_blur_kernel(
    input_ptr,     
    kernel_ptr,        
    output_ptr,      
    height,           
    width,             
    kernel_height,      
    kernel_width,       
    stride_input,   
    stride_output,     
    BLOCK_SIZE_H: tl.constexpr,  
    BLOCK_SIZE_W: tl.constexpr,  
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    
    h_offsets = pid_h * BLOCK_SIZE_H + tl.arange(0, BLOCK_SIZE_H)
    w_offsets = pid_w * BLOCK_SIZE_W + tl.arange(0, BLOCK_SIZE_W)
    
    kernel_center_h = kernel_height // 2
    kernel_center_w = kernel_width // 2
    
    output_block = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_W), dtype=tl.float32)
    
    for kh in range(kernel_height):
        for kw in range(kernel_width):
            input_h = h_offsets[:, None] + kh - kernel_center_h
            input_w = w_offsets[None, :] + kw - kernel_center_w
            
            mask_h = (input_h >= 0) & (input_h < height)
            mask_w = (input_w >= 0) & (input_w < width)
            mask = mask_h & mask_w
            
            input_idx = input_h * width + input_w
            
            input_val = tl.load(
                input_ptr + input_idx,
                mask=mask,
                other=0.0
            )
            
            kernel_idx = kh * kernel_width + kw
            kernel_val = tl.load(kernel_ptr + kernel_idx)
            
            output_block += input_val * kernel_val
    
    output_mask = (h_offsets[:, None] < height) & (w_offsets[None, :] < width)
    
    output_idx = h_offsets[:, None] * width + w_offsets[None, :]
    
    tl.store(
        output_ptr + output_idx,
        output_block,
        mask=output_mask
    )

def solve(image, kernel, output, input_rows, input_cols, kernel_rows, kernel_cols):
    BLOCK_SIZE_H = 4
    BLOCK_SIZE_W = 4
    
    grid = (
        triton.cdiv(input_rows, BLOCK_SIZE_H),
        triton.cdiv(input_cols, BLOCK_SIZE_W)
    )
    
    stride_input = input_cols  
    stride_output = input_cols
    
    gaussian_blur_kernel[grid](
        image, kernel, output,
        input_rows, input_cols,
        kernel_rows, kernel_cols,
        stride_input,
        stride_output,
        BLOCK_SIZE_H=BLOCK_SIZE_H,
        BLOCK_SIZE_W=BLOCK_SIZE_W,
    )