"""CUDA-only W1A32 kernels. No dense Q/K matrix is allocated in global memory."""
import torch
import triton
import triton.language as tl


@triton.jit
def _sign_sum(X, Bits, Scale, Bias, Out, M, D: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Each bit controls the sign of one FP32 activation. One scale per output.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BK, BN), dtype=tl.float32)
    for block in range(0, D // BK):
        k = block * BK + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * D + k[None, :], mask=m[:, None] < M, other=0.)
        byte = tl.load(Bits + (k[:, None] // 8) * (2 * D) + n[None, :]).to(tl.int32)
        pos = ((byte >> (k[:, None] % 8)) & 1) != 0
        val = x[:, :, None]
        acc += tl.where(pos[None, :, :], val, -val)
    y = tl.sum(acc, axis=1)
    y = y * tl.load(Scale + n)[None, :] + tl.load(Bias + n)[None, :]
    tl.store(Out + m[:, None] * (3 * D) + n[None, :], y, mask=m[:, None] < M)


@triton.jit
def _tile_dot(X, Bits, Scale, Bias, Out, M, D: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Decode only the current tile in registers. Keep the FP32 dot product.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(0, D // BK):
        k = block * BK + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * D + k[None, :], mask=m[:, None] < M, other=0.)
        byte = tl.load(Bits + (k[:, None] // 8) * (2 * D) + n[None, :]).to(tl.int32)
        pos = ((byte >> (k[:, None] % 8)) & 1) != 0
        w = tl.where(pos, 1.0, -1.0)
        acc += tl.dot(x, w, allow_tf32=False)
    y = acc * tl.load(Scale + n)[None, :] + tl.load(Bias + n)[None, :]
    tl.store(Out + m[:, None] * (3 * D) + n[None, :], y, mask=m[:, None] < M)


def project(x, bits, scale, bias, kernel):
    """Fill Q and K in a fused QKV output. Caller fills the remaining V columns."""
    rows, d = x.shape
    if kernel == "sign":
        fn, bm, bn, bk = _sign_sum, 4, 32, 32
    elif kernel == "dot":
        fn, bm, bn, bk = _tile_dot, 64, 64, 32
    else:
        raise ValueError(kernel)
    if (not x.is_cuda or x.dtype != torch.float32 or not x.is_contiguous()
            or d % bk or (2 * d) % bn or rows <= 0 or rows * 3 * d >= 2**31
            or bits.shape != (d // 8, 2 * d) or bits.dtype != torch.uint8
            or scale.shape != (2 * d,) or bias.shape != (3 * d,)
            or scale.dtype != x.dtype or bias.dtype != x.dtype
            or any(t.device != x.device or not t.is_contiguous() for t in (bits, scale, bias))):
        raise ValueError("Invalid CUDA W1A32 projection layout or dtype")
    out = x.new_empty((rows, 3 * d))
    grid = (triton.cdiv(rows, bm), 2 * d // bn)
    with torch.cuda.device(x.device):
        fn[grid](x, bits, scale, bias, out, rows, d, bm, bn, bk, num_warps=4, num_stages=2)
    return out
