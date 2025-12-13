import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(input, output, n_elements, BLOCK_SIZE: tl.constexpr):

    pid = tl.program_id(axis=0)

    input_block_ptr = tl.make_block_ptr(
        input, 
        offsets = (pid * BLOCK_SIZE, ),
        strides = (1, ),
        shape = (n_elements, ),
        block_shape = (BLOCK_SIZE, ),
        order = (0,)
    )

    input_vals = tl.load(input_block_ptr, boundary_check=(0, ))

    output_vals = tl.maximum(input_vals, 0)

    output_block_ptr = tl.make_block_ptr(

        output,
        offsets = (pid * BLOCK_SIZE, ),
        strides = (1, ),
        shape = (n_elements, ),
        block_shape = (BLOCK_SIZE, ),
        order = (0,)
    )

    tl.store(output_block_ptr, output_vals, boundary_check=(0,))
    
def solve(input: torch.Tensor, output: torch.Tensor, N: int):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    relu_kernel[grid](input, output, N, BLOCK_SIZE)


