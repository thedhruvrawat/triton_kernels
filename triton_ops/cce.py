import torch
import triton
import triton.language as tl

@triton.jit
def _cce_kernel(
    logits_ptr: tl.tensor, labels_ptr: tl.tensor, part_loss_ptr: tl.tensor,
    n, c,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    logits_ptr += pid * c
    labels_ptr += pid
    part_loss_ptr += pid
    off = tl.arange(0, BLOCK)
    mask = off < c
    logits = tl.load(logits_ptr + off, mask=mask, other=float('-inf'))
    label = tl.load(labels_ptr)
    lse = tl.log(tl.sum(tl.exp(logits), axis=0))
    label_logit = tl.sum(tl.where(off == label, logits, 0.0))
    loss = lse - label_logit
    tl.store(part_loss_ptr, loss)


def solve(logits: torch.Tensor, true_labels: torch.Tensor, loss: torch.Tensor, N: int, C: int):
    part_loss = torch.empty((N,), device=logits.device, dtype=loss.dtype)
    grid = (N, )
    BLOCK = triton.next_power_of_2(C)
    _cce_kernel[grid](
        logits, true_labels, part_loss,
        N, C,
        BLOCK=BLOCK
    )
    loss[0] = part_loss.sum() / N