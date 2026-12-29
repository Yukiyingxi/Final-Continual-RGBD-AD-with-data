"""Inference-only packed Q/K projections for I-binary-attention."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from models.vision_transformer import BinaryQKLinear

FORMAT = "rgbd.w1a32.qk.lsb.v1"
BLOCKS = (1, 2, 3, 4, 5, 6)  # zero based


def pack_rows(w):
    """bits[k//8, n], little endian, bit k%8 = (weight[n,k] >= 0)."""
    if w.ndim != 2 or w.shape[1] % 8 or w.dtype != torch.float32:
        raise ValueError("Expected an FP32 matrix with width divisible by eight")
    if not torch.isfinite(w).all():
        raise ValueError("Cannot quantize non-finite Q/K weights")
    scales = w.abs().mean(1, keepdim=True).flatten()
    pos = (w >= 0).reshape(w.shape[0], -1, 8).to(torch.int32)
    shifts = torch.arange(8, device=w.device, dtype=torch.int32)
    bits = (pos << shifts).sum(-1, dtype=torch.int32).to(torch.uint8).T.contiguous()
    return bits, scales


def unpack_rows(bits, scales):
    """Dense oracle for tests and export checks only."""
    shifts = torch.arange(8, device=bits.device, dtype=torch.int32)
    pos = ((bits.T.int().unsqueeze(-1) >> shifts) & 1).reshape(len(scales), -1)
    s = scales[:, None]
    return torch.where(pos.bool(), s, -s)


class PackedQKV(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        if dim % 8 or kernel not in ("dot", "sign", "reference"):
            raise ValueError("Invalid packed dimension or kernel")
        self.kernel = kernel
        self.register_buffer("bits", torch.empty(dim // 8, 2 * dim, dtype=torch.uint8))
        self.register_buffer("scale", torch.empty(2 * dim, dtype=torch.float32))
        self.register_buffer("v_weight", torch.empty(dim, dim, dtype=torch.float32))
        self.register_buffer("bias", torch.empty(3 * dim, dtype=torch.float32))

    @classmethod
    @torch.no_grad()
    def convert(cls, src, kernel):
        if not isinstance(src, BinaryQKLinear) or src.bias is None:
            raise ValueError("Expected fused BinaryQKLinear with bias")
        d = src.in_features
        obj = cls(d, kernel)
        w = src.weight[:2*d]
        obj.bits, obj.scale = pack_rows(w)
        scale = w.abs().mean(1, keepdim=True)
        if not torch.equal(unpack_rows(obj.bits, obj.scale), torch.where(w >= 0, scale, -scale)):
            raise RuntimeError("Q/K round-trip failed")
        # Never serialize views backed by the entire original QKV storage.
        obj.v_weight = src.weight[2*d:].detach().clone()
        obj.bias = src.bias.detach().clone()
        return obj.eval()

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("PackedQKV requires eval() and torch.no_grad() or inference_mode()")
        d = self.v_weight.size(0)
        if x.dtype != torch.float32 or x.shape[-1] != d:
            raise ValueError("W1A32 expects FP32 activations with the original width")
        if self.kernel == "reference":
            w = torch.cat((unpack_rows(self.bits, self.scale), self.v_weight))
            return F.linear(x, w, self.bias)
        from packed_qk_triton import project
        flat = x.reshape(-1, d).contiguous()
        out = project(flat, self.bits, self.scale, self.bias, self.kernel)
        torch.addmm(self.bias[2*d:], flat, self.v_weight.T, out=out[:, 2*d:])
        return out.view(*x.shape[:-1], 3*d)


def replace_qkv(model, kernel, *, empty=False):
    found = tuple(i for i, b in enumerate(model.decoder) if isinstance(b.attn.qkv, BinaryQKLinear))
    if found != BLOCKS or len(model.decoder) != 8:
        raise ValueError(f"Expected binary blocks 2-7, got zero-based {found}")
    for i in BLOCKS:
        attn = model.decoder[i].attn
        src = attn.qkv
        attn.qkv = (PackedQKV(src.in_features, kernel) if empty
                    else PackedQKV.convert(src, kernel))
    return model.requires_grad_(False).eval()


def select_kernel(model, kernel):
    if kernel not in ("sign", "dot", "reference"):
        raise ValueError(kernel)
    for i in BLOCKS:
        layer = model.decoder[i].attn.qkv
        if not isinstance(layer, PackedQKV):
            raise ValueError("Expected a packed model")
        layer.kernel = kernel
    return model


def load_into(model, path, kernel="sign", device="cuda"):
    """Load into an unmodified I-branch architecture built with binary_qk=True."""
    artifact = torch.load(Path(path), map_location="cpu", weights_only=True)
    return restore_artifact(model, artifact, kernel, device)


def restore_artifact(model, artifact, kernel, device):
    if artifact.get("format") != FORMAT or tuple(artifact["blocks"]) != BLOCKS:
        raise ValueError("Not an I-branch packed QK artifact")
    state = artifact["model"]
    for i in BLOCKS:
        prefix = f"decoder.{i}.attn.qkv."
        for name in ("bits", "scale", "v_weight", "bias"):
            wanted = torch.uint8 if name == "bits" else torch.float32
            if state[prefix + name].dtype != wanted:
                raise ValueError(f"Unexpected dtype for {prefix}{name}")
    replace_qkv(model, kernel, empty=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
