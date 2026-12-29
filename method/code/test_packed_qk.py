"""Run python -m unittest -v test_packed_qk from method/code."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from deploy_binary_qk import (architecture, check_source, compare_tensor, decoder_check, export_reload,
                              frozen_dense, load_deployment, validate_kernels)
from models.vision_transformer import BinaryQKLinear, LinearAttention2
from packed_qk import BLOCKS, FORMAT, PackedQKV, pack_rows, replace_qkv, unpack_rows


class MiniModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.ModuleList(nn.Module() for _ in range(8))
        for i, layer in enumerate(self.decoder):
            layer.attn = LinearAttention2(32, 4, True, eps=1e-8, binary_qk=i in BLOCKS)

    def forward(self, x):
        for layer in self.decoder:
            x = x + layer.attn(x)[0]
        return x


class PackedTests(unittest.TestCase):
    def test_b4_geometry_and_legacy_loader(self):
        cfg = dict(backbone="dinov2reg_vit_base_14", binary_qk=True, crop_size=392,
                   dropout=.4, linear_attention_eps=1e-8, feature_jitter_scale=20.,
                   feature_jitter_prob=1.)
        # Use the real decoder shapes without allocating the encoder or a 500 MiB file.
        with patch("dinov2.models.vision_transformer.vit_base", return_value=nn.Identity()), \
                tempfile.TemporaryDirectory() as folder, torch.device("meta"):
            for mode, width in (("baseline", 3072), ("b4", 1536)):
                qat = architecture(dict(cfg, mlp_width=width))
                state = dict(kind="stage", stage=1, seen=["a"], setting="6-4", config=cfg,
                             pruning=dict(mode=mode, width=width), model=qat.state_dict())
                config = check_source(state, "6-4", 1, ["a"])
                self.assertEqual(config["mlp_width"], width)
                if mode == "baseline":
                    del config["mlp_width"]  # Files exported before the merge.
                path = Path(folder) / "packed.pth"
                packed = replace_qkv(qat, "sign", empty=True)
                # Older weights_only loaders cannot deserialize meta uint8.
                # test_roundtrip covers real disk serialization separately.
                artifact = dict(config=config, format=FORMAT, blocks=BLOCKS, model=packed.state_dict())
                with patch("deploy_binary_qk.torch.load", return_value=artifact):
                    loaded = load_deployment(path, device="meta")
                for i, block in enumerate(loaded.decoder):
                    hidden = width if 1 <= i <= 6 else 3072
                    self.assertEqual(block.mlp.fc1.weight.shape, (hidden, 768))
                    self.assertEqual(block.mlp.fc2.weight.shape, (768, hidden))
                    self.assertEqual(isinstance(block.attn.qkv, PackedQKV), 1 <= i <= 6)
                state["model"]["decoder.1.mlp.fc2.weight"] = torch.empty(768, 999)
                with self.assertRaisesRegex(ValueError, "geometry at block 2"):
                    check_source(state, "6-4", 1, ["a"])
                state["pruning"]["width"] = 999
                with self.assertRaisesRegex(ValueError, "Expected dense or B4"):
                    check_source(state, "6-4", 1, ["a"])
            control = architecture(config, fp32_control=True)
            for block in control.decoder:
                self.assertEqual(block.mlp.fc1.out_features, 3072)
                self.assertIs(type(block.attn.qkv), nn.Linear)

    def test_decoder_diagnostics_and_token_gate(self):
        ref = torch.tensor([0., 4096.]).reshape(1, 2, 1, 1)
        val = ref + torch.tensor([.0005, .015625]).reshape_as(ref)
        stats = {}
        self.assertFalse(decoder_check(stats, ref, val, 1e-4, 1e-4, "elementwise"))
        self.assertEqual(stats["raw_max_abs"], .015625)
        self.assertEqual(stats["raw_failed"], 1)
        self.assertEqual(stats["raw_worst"]["ref"], 0.)
        self.assertTrue(decoder_check({}, ref, val, 1e-4, 1e-4, "token"))
        # A large neighboring feature must never hide a bad or zero-norm token.
        zeros = torch.zeros_like(ref)
        both = torch.cat([ref, zeros], dim=3)
        bad = torch.cat([val, zeros + .001], dim=3)
        self.assertFalse(decoder_check({}, both, bad, 1e-4, 1e-4, "token"))
        self.assertFalse(decoder_check({}, ref, ref*1.01, 1e-4, 1e-4, "token"))
        with self.assertRaises(RuntimeError):
            decoder_check({}, ref, val*float("nan"), 1e-4, 1e-4, "token")

    def test_kernel_failure_does_not_hide_next_report(self):
        opts = SimpleNamespace(seed=1, decoder_check="token")
        reports = [{"failures": []}, {"failures": ["heatmap"]}, {"failures": []}]
        with tempfile.TemporaryDirectory() as folder, patch("deploy_binary_qk.select_kernel"), \
                patch("deploy_binary_qk.check_outputs", side_effect=reports) as check:
            with self.assertRaisesRegex(RuntimeError, "heatmap"):
                validate_kernels(nn.Identity(), nn.Identity(), ["sign", "dot"], None, None,
                                 [], opts, Path(folder), lambda _: None)
            data = json.loads((Path(folder)/"equivalence.json").read_text())
            self.assertEqual(list(data), ["reference", "sign", "dot"])
            self.assertEqual([call.args[-1] for call in check.call_args_list],
                             ["elementwise", "token", "token"])

    def test_lsb_and_zero(self):
        w = torch.tensor([[0., -2., 3., 4., -1., 0., 7., -3.], [0.]*8])
        bits, scale = pack_rows(w)
        self.assertEqual(bits.tolist(), [[109, 255]])
        s = w.abs().mean(dim=1, keepdim=True)
        self.assertTrue(torch.equal(unpack_rows(bits, scale), torch.where(w >= 0, s, -s)))
        with self.assertRaises(ValueError):
            pack_rows(w[:, :7])
        with self.assertRaises(ValueError):
            pack_rows(w * float("nan"))

    @torch.no_grad()
    def test_signed_accumulation_and_strided_output(self):
        torch.manual_seed(37)
        ref = BinaryQKLinear(768)
        obj = PackedQKV.convert(ref, "reference")
        x = torch.randn(5, 768)
        y = torch.empty(5, 2304)
        acc = torch.zeros(5, 32, 1536)
        for k in torch.arange(768).split(32):
            byte = obj.bits[k // 8].int()
            pos = (byte >> (k[:, None] % 8)) & 1
            val = x[:, k, None]
            acc += torch.where(pos.bool(), val, -val)
        y[:, :1536] = acc.sum(1) * obj.scale + obj.bias[:1536]
        torch.addmm(obj.bias[1536:], x, obj.v_weight.T, out=y[:, 1536:])
        torch.testing.assert_close(y, ref(x), atol=1e-4, rtol=1e-4)

    @torch.no_grad()
    def test_roundtrip(self):
        torch.manual_seed(47)
        # Match architecture(): both sides must use frozen FP32 kernels for exact equality.
        model = MiniModel().requires_grad_(False).eval()
        original = copy.deepcopy(model.state_dict())
        x = torch.randn(2, 19, 32)
        with tempfile.TemporaryDirectory() as folder:
            packed, sizes = export_reload(model, {}, Path(folder), "cpu", "reference")
            self.assertEqual(sizes["qk_after_bytes"], 6*64*(4+4))
            self.assertEqual(sizes["qk_before_bytes"], 6*64*32*4)
            for i in BLOCKS:
                self.assertNotIn(f"decoder.{i}.attn.qkv.weight", packed.state_dict())
            self.assertTrue(torch.equal(model(x), packed(x)))
            self.assertTrue(torch.equal(model(x), frozen_dense(model, packed)(x)))
            torch.testing.assert_close(original, model.state_dict(), rtol=0, atol=0)

    def test_guards(self):
        layer = PackedQKV.convert(BinaryQKLinear(32), "reference")
        with self.assertRaises(RuntimeError):
            layer(torch.randn(2, 32))
        for x in [float("nan"), float("inf"), 1.]:
            with self.assertRaises(RuntimeError):
                compare_tensor({}, "test", torch.zeros(1), torch.tensor([x]), 1e-4, 1e-4)
        state = dict(kind="stage", stage=0, seen=["a"], setting="10-0", config={"binary_qk": False})
        with self.assertRaises(ValueError):
            check_source(state, "10-0", 0, ["a"])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and Triton")
    @torch.no_grad()
    def test_real_kernels(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(42)
        ref = BinaryQKLinear(768).cuda().eval()
        ref.weight[0].zero_()
        ref.weight[1, ::7] = 0.
        for kernel in ("sign", "dot"):
            packed = PackedQKV.convert(ref, kernel)
            for n in (1, 65, 789):
                x = torch.randn(2, 768, n, device="cuda").transpose(1, 2)
                torch.testing.assert_close(packed(x), ref(x), atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
