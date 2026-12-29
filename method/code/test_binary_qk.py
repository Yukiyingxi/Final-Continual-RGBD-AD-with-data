"""CPU checks for the I branch. No pretrained weights or dataset required."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

import train_mvtec3d_jitter_class_continual as train
from models.vision_transformer import BinaryQKLinear, LinearAttention2


class BinaryQKTest(unittest.TestCase):
    def test_scales_bias_v_and_clipped_ste(self):
        layer = BinaryQKLinear(2)
        w = torch.tensor([[0., -.4], [.3, .5], [-2., .5], [.9, -.1],
                          [1.5, -.8], [.1, -2.]])
        with torch.no_grad():
            layer.weight.copy_(w)
        effective = torch.tensor([[.2, -.2], [.4, .4], [-1.25, 1.25], [.5, -.5],
                                  [1.5, -.8], [.1, -2.]])
        x = torch.eye(2, requires_grad=True)
        y = layer(x)
        torch.testing.assert_close(y, effective.T + layer.bias)
        y.sum().backward()
        grad = torch.ones_like(w)
        grad[2, 0] = 0
        torch.testing.assert_close(layer.weight.grad, grad)
        torch.testing.assert_close(x.grad, effective.sum(0).expand_as(x))
        torch.testing.assert_close(layer.bias.grad, torch.full_like(layer.bias, 2))
        with torch.no_grad():
            torch.testing.assert_close(layer.eval()(x), y)
        self.assertTrue(torch.equal(layer.weight, w))

    def test_attention_matches_explicit_qk_only(self):
        torch.manual_seed(42)
        ref = LinearAttention2(8, 2, qkv_bias=True, eps=1e-8)
        qk = LinearAttention2(8, 2, qkv_bias=True, eps=1e-8, binary_qk=True)
        qk.load_state_dict(ref.state_dict(), strict=True)
        with torch.no_grad():
            for row in ref.qkv.weight[:16]:
                row.copy_(torch.where(row >= 0, 1., -1.) * row.abs().mean())
        x = torch.randn(2, 7, 8)
        torch.testing.assert_close(qk(x), ref(x))

    def test_full_decoder_without_encoder_or_data(self):
        args = train.build_parser().parse_args([
            "--output-dir", ".", "--prune-mode", "baseline", "--binary-qk"])
        train.setup_seed(1)
        with patch.object(train.vit_encoder, "load", return_value=nn.Identity()):
            model = train.build_model(args, "cpu")
        train.configure_continual_trainability(model)
        bank = train.build_bank(model, args)
        x = torch.randn(1, 9, 768)
        for i, block in enumerate(model.decoder):
            self.assertEqual(block.mlp.fc1.out_features, 3072)
            self.assertEqual(block.mlp.fc2.in_features, 3072)
            self.assertEqual(isinstance(block.attn.qkv, BinaryQKLinear), 1 <= i <= 6)
            self.assertIn(f"decoder.{i}.attn.qkv", bank.modules)
            x = block(x)
        self.assertTrue(torch.isfinite(x).all())
        x.square().mean().backward()
        for block in model.decoder:
            for grad in block.attn.qkv.weight.grad.chunk(3):
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        model.eval()
        with torch.no_grad():
            features = torch.randn(1, 789, 768)
            for block in model.decoder:
                features = block(features)
            self.assertEqual(tuple(features.shape), (1, 789, 768))
            self.assertTrue(torch.isfinite(features).all())

    def test_packed_training_dispatch(self):
        args = train.build_parser().parse_args([
            "--output-dir", ".", "--binary-qk", "--w1-train-kernel", "dot"])
        with patch.object(train.vit_encoder, "load", return_value=nn.Identity()):
            model = train.build_model(args, "cpu")
        for i, block in enumerate(model.decoder):
            self.assertEqual(getattr(block.attn.qkv, "w1_kernel", None),
                             "dot" if 1 <= i <= 6 else None)
            self.assertEqual(block.mlp.fc1.out_features, 3072)
        self.assertFalse(any("bits" in key for key in model.state_dict()))

    def test_stage_qk_restore(self):
        self._check_stage("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and Triton")
    def test_stage_qk_sign_cuda(self):
        self._check_stage("cuda")

    def _check_stage(self, device):
        import logging
        from packed_qk import BLOCKS, PackedQKV
        from test_packed_qk import MiniModel

        torch.manual_seed(47)
        model = MiniModel().to(device)
        layers = [b.attn.qkv for b in model.decoder]
        x = torch.randn(2, 13, 32, device=device)
        args = (model, None, None, None, None, 0, None, logging.getLogger("test"))

        def check(net, *unused):
            self.assertFalse(net.training or torch.is_grad_enabled())
            for i, block in enumerate(net.decoder):
                layer = block.attn.qkv
                if i not in BLOCKS:
                    self.assertIs(layer, layers[i])
                    continue
                self.assertIsInstance(layer, PackedQKV)
                self.assertEqual(layer.kernel, "sign")
                self.assertEqual(layer.bits.dtype, torch.uint8)
                if device == "cuda":
                    torch.testing.assert_close(layer(x), layers[i](x), atol=1e-4, rtol=1e-4)
            return True

        with patch.object(train, "_evaluate", side_effect=check):
            self.assertTrue(train.evaluate(*args, pack_qk=True))
        with patch.object(train, "_evaluate", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                train.evaluate(*args, pack_qk=True)
        for i, block in enumerate(model.decoder):
            self.assertIs(block.attn.qkv, layers[i])
        model(x).sum().backward()
        for i in BLOCKS:
            self.assertIsNotNone(layers[i].weight.grad)
            self.assertIn(f"decoder.{i}.attn.qkv.weight", model.state_dict())


if __name__ == "__main__":
    unittest.main()
