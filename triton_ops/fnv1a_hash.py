import torch
import triton
import triton.language as tl


@triton.jit
def fnv1a_hash_kernel(
    input,
    output,
    n_elements,
    n_rounds,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    input = input.to(tl.pointer_type(tl.int32))
    input_offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    input_mask = input_offsets < n_elements

    input_values = tl.load(input + input_offsets, mask=input_mask)

    FNV_PRIME = 16777619
    OFFSET_BASIS = 2166136261

    for _ in range(n_rounds):
        hash_val = tl.full([BLOCK_SIZE], OFFSET_BASIS, dtype=tl.int32)
        for byte_pos in range(4):
            byte = (input_values >> (byte_pos * 8)) & 0xFF
            hash_val = (hash_val ^ byte) * FNV_PRIME
        input_values = hash_val

    tl.store(output + input_offsets, input_values, mask=input_mask)

def solve(input: torch.Tensor, output: torch.Tensor, N: int, R: int):
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    fnv1a_hash_kernel[grid](
        input,
        output,
        N,
        R,
        BLOCK_SIZE
    )