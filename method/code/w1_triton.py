"""Dynamic Q/K packing and transposed packed projection for training."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(W, Bits, D: tl.constexpr):
    # Same [input byte, output channel], LSB-first format as packed_qk.py.
    n = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.program_id(1) * 32 + tl.arange(0, 32)
    b = tl.arange(0, 8)
    w = tl.load(W + n[:, None, None] * D + j[None, :, None] * 8 + b[None, None, :])
    byte = tl.sum((w >= 0.).to(tl.int32) << b[None, None, :], axis=2)
    tl.store(Bits + j[None, :] * (2 * D) + n[:, None], byte.to(tl.uint8))


@triton.jit
def _add_qk_dx(G, Bits, Scale, DX, M, D: tl.constexpr, SIGN: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    if SIGN:
        sums = tl.zeros((BM, BK, BN), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(0, 2 * D // BK):
        k = block * BK + tl.arange(0, BK)
        g = tl.load(G + m[:, None] * (3 * D) + k[None, :], mask=m[:, None] < M, other=0.)
        scale = tl.load(Scale + k)
        byte = tl.load(Bits + (n[None, :] // 8) * (2 * D) + k[:, None]).to(tl.int32)
        pos = ((byte >> (n[None, :] % 8)) & 1) != 0
        if SIGN:
            v = (g * scale[None, :])[:, :, None]
            sums += tl.where(pos[None, :, :], v, -v)
        else:
            w = tl.where(pos, scale[:, None], -scale[:, None])
            acc += tl.dot(g, w, allow_tf32=False)
    if SIGN:
        acc = tl.sum(sums, axis=1)
    dst = DX + m[:, None] * D + n[None, :]
    v_grad = tl.load(dst, mask=m[:, None] < M, other=0.)
    tl.store(dst, v_grad + acc, mask=m[:, None] < M)


def pack(qk):
    rows, d = qk.shape
    if (not qk.is_cuda or qk.dtype != torch.float32 or not qk.is_contiguous()
            or d != 768 or rows != 2 * d):
        raise ValueError("Expected contiguous CUDA FP32 Q/K rows [1536, 768]")
    bits = qk.new_empty((d // 8, rows), dtype=torch.uint8)
    with torch.cuda.device(qk.device):
        _pack[(rows // 16, d // 256)](qk, bits, d)
    return bits


def add_qk_dx(g, bits, scale, dx, kernel):
    # All layouts validated by packed_projection, with g made contiguous in backward.
    rows, d = dx.shape
    sign = kernel == "sign"
    bm, bn = (4, 32) if sign else (64, 64)
    with torch.cuda.device(dx.device):
        _add_qk_dx[(triton.cdiv(rows, bm), d // bn)](
            g, bits, scale, dx, rows, d, sign, bm, bn, 32, num_warps=4, num_stages=2)
