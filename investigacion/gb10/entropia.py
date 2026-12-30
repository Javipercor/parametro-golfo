"""Entropía cruzada por token con reducciones FP32 para el vocabulario de 16k.

Evita escribir la distribución de todo el vocabulario en FP32 en memoria
compartida con la CPU. El modelo exportado utiliza las operaciones de PyTorch.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(x, y, lse, loss, V: tl.constexpr):
    i = tl.program_id(0)
    idx = tl.arange(0, V)
    row = x + i * V
    z = tl.load(row + idx).to(tl.float32)
    top = tl.max(z, 0)
    log_sum = tl.log(tl.sum(tl.exp(z - top), 0))
    target = tl.load(y + i)
    gold = tl.load(row + target, (target >= 0) & (target < V), other=float("nan")).to(tl.float32)
    tl.store(lse + i, log_sum + top)
    tl.store(loss + i, (top - gold) + log_sum)


@triton.jit
def _backward(x, y, lse, grad, out, V: tl.constexpr):
    i = tl.program_id(0)
    idx = tl.arange(0, V)
    z = tl.load(x + i * V + idx).to(tl.float32)
    gold = tl.load(y + i)
    prob = tl.exp(z - tl.load(lse + i))
    dx = (prob - (idx == gold).to(tl.float32)) * tl.load(grad + i)
    tl.store(out + i * V + idx, dx)


class _Entropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        size = logits.size(-1)
        if logits.shape[:-1] != targets.shape or size != 16384 or not logits.is_contiguous():
            raise ValueError("Se requieren logits contiguos de 16.384 entradas por objetivo")
        targets = targets.contiguous()
        loss = torch.empty_like(targets, dtype=torch.float32)
        lse = torch.empty_like(loss)
        _forward[(targets.numel(),)](logits, targets, lse, loss, size, num_warps=8)
        ctx.save_for_backward(logits, targets, lse)
        return loss

    @staticmethod
    def backward(ctx, grad):
        logits, targets, lse = ctx.saved_tensors
        out = torch.empty_like(logits)
        _backward[(targets.numel(),)](logits, targets, lse, grad.contiguous(), out,
                                     logits.size(-1), num_warps=8)
        return out, None


def entropy(logits, targets):
    """Solo para los objetivos del corpus ya validado. Sin padding ni ignore_index."""
    return _Entropy.apply(logits, targets)
