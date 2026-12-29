"""Compare packed training with the I-branch QAT oracle, including its STE."""
import copy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from models.vision_transformer import BinaryQKLinear
from packed_qk import pack_rows, unpack_rows
from w1_ops import _PackedQKV


def reference_project(x, bits, scale, bias, kernel):
    out = x.new_empty(x.shape[0], bias.numel())
    out[:, :len(scale)] = x @ unpack_rows(bits, scale).T + bias[:len(scale)]
    return out


def reference_dx(g, bits, scale, dx, kernel):
    dx.add_(g[:, :len(scale)] @ unpack_rows(bits, scale))


class PackedTrainingTest(unittest.TestCase):
    def check_projection(self, device, kernel, d, tokens):
        torch.manual_seed(17)
        qat = BinaryQKLinear(d).to(device)
        with torch.no_grad():
            qat.weight[0, :5] = qat.weight.new_tensor([0., -1., 1., -1.01, 1.01])
            qat.weight[-1, 0] = -1.2
        packed = copy.deepcopy(qat)
        packed.w1_kernel = kernel
        for step in range(2):
            # Incremental training freezes the bias. Force changed signs on step 2.
            for layer in (qat, packed):
                layer.bias.requires_grad_(step == 0)
                if step:
                    with torch.no_grad():
                        layer.weight[:d].neg_()
            x = torch.randn(1, d, tokens, device=device).transpose(1, 2).requires_grad_()
            g = torch.randn(1, 3*d, tokens, device=device).transpose(1, 2)
            if device == "cuda":
                from w1_triton import pack
                w = packed.weight[:2*d].detach()
                self.assertTrue(torch.equal(pack(w), pack_rows(w)[0]))
                actual = packed(x)
            else:
                actual = _PackedQKV.apply(x, packed.weight, packed.bias, kernel)
            expected = qat(x)

            def gradients(y, layer):
                params = [x, layer.weight] + ([] if step else [layer.bias])
                return torch.autograd.grad(y, params, g)

            a = (actual, *gradients(actual, packed))
            b = (expected, *gradients(expected, qat))
            for key, new, old in zip(("out", "dx", "dw", "db"), a, b):
                if device == "cuda":
                    print(kernel, step, key, "max_abs", (new-old).abs().max().item())
                torch.testing.assert_close(new, old, rtol=1e-4, atol=1e-4)
            with torch.no_grad():
                for layer, grad in ((packed, a[2]), (qat, b[2])):
                    layer.weight.add_(grad, alpha=-1e-4)
                torch.testing.assert_close(packed.weight, qat.weight, rtol=1e-5, atol=1e-6)

    def test_cpu_backward_with_reference_primitives(self):
        # Exercise the actual autograd wrapper independently of CUDA compilation.
        ops = SimpleNamespace(pack=lambda w: pack_rows(w)[0], add_qk_dx=reference_dx)
        with patch.dict(sys.modules, {"w1_triton": ops, "packed_qk_triton":
                                     SimpleNamespace(project=reference_project)}):
            self.check_projection("cpu", "sign", 32, 17)

    def test_cpu_cannot_silently_fall_back(self):
        layer = BinaryQKLinear(768)
        layer.w1_kernel = "dot"
        with self.assertRaisesRegex(ValueError, "CUDA"):
            layer(torch.zeros(1, 768))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton")
    def test_cuda_training(self):
        previous = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", previous)
        torch.backends.cuda.matmul.allow_tf32 = False
        for kernel in ("dot", "sign"):
            with self.subTest(kernel=kernel):
                self.check_projection("cuda", kernel, 768, 789)


if __name__ == "__main__":
    unittest.main(verbosity=2)
