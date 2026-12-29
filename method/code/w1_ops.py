"""W1A32 training with FP32 master parameters and the original clipped STE."""
import torch
from torch.autograd.function import once_differentiable


class _PackedQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, kernel):
        from packed_qk_triton import project
        from w1_triton import pack

        d = weight.shape[1]
        flat = x.contiguous().view(-1, d)
        qk = weight[:2*d]
        # Rebuild each invocation, including after optimizer / null-space updates.
        scale = qk.abs().mean(dim=1, keepdim=True).view(-1)
        bits = pack(qk)
        out = project(flat, bits, scale, bias, kernel)
        torch.addmm(bias[2*d:], flat, weight[2*d:].T, out=out[:, 2*d:])
        ctx.save_for_backward(flat, weight, bits, scale)
        ctx.input_shape = x.shape
        ctx.kernel = kernel
        return out.view(*x.shape[:-1], 3*d)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        from w1_triton import add_qk_dx

        flat, weight, bits, scale = ctx.saved_tensors
        d = weight.shape[1]
        g = grad_output.contiguous().view(-1, 3*d)
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(g[:, 2*d:], weight[2*d:])
            add_qk_dx(g, bits, scale, dx, ctx.kernel)
            dx = dx.view(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            # Neither operand of dW is binary. Scale is detached, as in QAT.
            dw = torch.mm(g.T, flat)
            dw[:2*d].masked_fill_(weight[:2*d].abs() > 1, 0.)
        if ctx.needs_input_grad[2]:
            db = g.sum(0)
        return dx, dw, db, None


def packed_projection(x, weight, bias, kernel):
    if kernel not in ("dot", "sign"):
        raise ValueError(f"Unknown W1 kernel: {kernel}")
    if (not x.is_cuda or torch.is_autocast_enabled() or x.dtype != torch.float32
            or x.ndim < 2 or x.shape[-1] != 768 or not x.numel()
            or weight.shape != (2304, 768) or bias is None or bias.shape != (2304,)
            or any(t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
                   for t in (weight, bias))):
        raise ValueError("W1 training needs CUDA FP32, dim=768, bias and no autocast")
    return _PackedQKV.apply(x, weight, bias, kernel)
