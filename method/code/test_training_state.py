"""Small CPU integration tests with the real trainer, projector and optimizer."""

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

import train_mvtec3d_jitter_class_continual as train
from training_state import save_state, write_metrics


class TinyBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(4, width)
        self.mlp.fc2 = nn.Linear(width, 4)

    def forward(self, x):
        if hasattr(self, "attn"):
            tokens = torch.stack((x, -x), dim=1)
            x = x + self.attn(tokens)[0][:, 0]
        h = torch.nn.functional.dropout(
            torch.nn.functional.gelu(self.mlp.fc1(x)), 0.2, self.training
        )
        return x + 0.1 * self.mlp.fc2(h)


def tiny_model(args, device, pruning=None):
    model = nn.Module()
    model.pruning = pruning or {"mode": args.prune_mode, "width": 3072}
    model.bottleneck = nn.Linear(4, 4)
    model.decoder = nn.ModuleList([
        TinyBlock(model.pruning["width"] if i in train.BLOCKS else 3072) for i in range(8)
    ])
    if args.binary_qk:
        for i, block in enumerate(model.decoder):
            block.attn = train.LinearAttention2(
                4, 2, eps=1e-8, binary_qk=i in train.BINARY_QK_BLOCKS)
    model.classifier = nn.Linear(4, 10, bias=False)
    model.feature_jitter_scale = model.feature_jitter_prob = 0
    return model.to(device)


def tiny_loss(model, image, labels, seen, iteration, args, disable_jitter=False):
    x = model.bottleneck(image)
    for block in model.decoder:
        x = block(x)
    recon = x.square().mean()
    cls = train.local_classification_loss(model.classifier(x), labels, seen)
    return recon + cls, recon, cls, {"jitter_rms": recon.detach(), "feature_rms": torch.ones(())}


def tiny_sets(args, categories, phase):
    datasets = []
    for name in categories:
        label = torch.full((4,), train.CLASS_TO_INDEX[name], dtype=torch.long)
        x = torch.arange(16).reshape(4, 4).float() / 16 + label[:, None] / 10
        datasets.append(TensorDataset(x, label, label, label, label))
    return datasets


class Interrupted(Exception):
    pass


class ResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, value in {
            "build_model": tiny_model, "make_sets": tiny_sets, "compute_loss": tiny_loss,
            "evaluate": lambda *a: None, "logger_for": lambda folder: logging.getLogger("test"),
        }.items():
            mock = patch.object(train, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def launch(self, folder, mode, *options, interrupt=None):
        dest = self.root / folder
        dest.mkdir(exist_ok=True)
        args = train.build_parser().parse_args([
            "--device", "cpu", "--setting", "6-4", "--batch-size", "4", "--workers", "0",
            "--base-iters", "10", "--prune-at", "7", "--score-iters", "3",
            "--incremental-iters", "5", "--save-every", "1", "--collect-batches", "1",
            "--cfns-rank", "2", "--dsns-rank", "2", "--rows-per-call", "2",
            "--prune-mode", mode, "--output-dir", str(dest), *options,
        ])

        def save_then_stop(state, path):
            save_state(state, path)
            if interrupt == (state["stage"], state.get("iteration")):
                raise Interrupted()

        with patch.object(train, "save_state", save_then_stop):
            train.main(args)
        return dest / ("pre_prune.pth" if mode == "shared" else "stage_1_checkpoint.pth")

    def read(self, path):
        return torch.load(path, map_location="cpu", weights_only=True)

    def test_binary_qk_resume_and_isolation(self):
        options = ("--binary-qk", "--log-every", "1")
        with self.assertRaises(ValueError):
            self.launch("wrong", "b4", *options)
        with self.assertRaises(ValueError):
            self.launch("wrong", "baseline", *options, "--from-shared", "pre_prune.pth")
        self.launch("fp", "baseline", "--stop-after-stage", "0")
        with self.assertRaisesRegex(ValueError, "Binary QK"):
            self.launch("fp", "baseline", *options, "--resume", "auto")
        with patch.object(train, "TaylorScores", side_effect=AssertionError("unexpected pruning")):
            reference = self.read(self.launch("ref", "baseline", *options))
            with self.assertRaises(Interrupted):
                self.launch("qk", "baseline", *options, interrupt=(1, 2))
            with self.assertRaisesRegex(ValueError, "Binary QK"):
                self.launch("qk", "baseline", "--resume", "auto")
            with self.assertRaisesRegex(ValueError, "kernel differs"):
                self.launch("qk", "baseline", *options, "--w1-train-kernel", "dot", "--resume", "auto")
            # Old I checkpoints predate the kernel option.
            path = self.root / "qk/latest.pth"
            old = self.read(path)
            self.assertEqual(old["config"].pop("w1_train_kernel"), "qat")
            save_state(old, path)
            resumed = self.read(self.launch("qk", "baseline", *options, "--resume", "auto"))
        self.assertEqual(resumed["pruning"], {"mode": "baseline", "width": 3072})
        self.assertTrue(resumed["config"]["binary_qk"])
        for field in ("model", "joint_cfns_dsns"):
            torch.testing.assert_close(reference[field], resumed[field], rtol=0, atol=0)
        stage0 = self.read(self.root / "qk/stage_0_checkpoint.pth")["model"]
        self.assertTrue(torch.equal(stage0["classifier.weight"][:6],
                                    resumed["model"]["classifier.weight"][:6]))
        self.assertFalse(torch.equal(stage0["classifier.weight"][6:],
                                     resumed["model"]["classifier.weight"][6:]))

    def test_packed_options_and_resume_classifier_guard(self):
        with self.assertRaisesRegex(ValueError, "requires --binary-qk"):
            self.launch("invalid", "baseline", "--w1-train-kernel", "sign")
        with self.assertRaises(Interrupted):
            self.launch("guard", "baseline", "--binary-qk", interrupt=(1, 2))
        path = self.root / "guard/latest.pth"
        state = self.read(path)
        state["model"]["classifier.weight"][0].add_(1)
        save_state(state, path)
        with self.assertRaisesRegex(ValueError, "Protected classifier rows"):
            self.launch("guard", "baseline", "--binary-qk", "--resume", "auto")

    def test_shared_fork_and_resume(self):
        reference = self.read(self.launch("reference", "b3"))
        with self.assertRaises(Interrupted):
            self.launch("shared", "shared", interrupt=(0, 5))
        shared = self.launch("shared", "shared", "--resume", "auto")
        self.assertEqual(self.read(shared)["taylor"]["counts"][1], 12)
        with self.assertRaises(Interrupted):
            self.launch("fork", "b3", "--from-shared", str(shared), interrupt=(0, 9))
        with self.assertRaises(Interrupted):
            self.launch("fork", "b3", "--resume", "auto", interrupt=(1, 2))
        resumed = self.read(self.launch("fork", "b3", "--resume", "auto"))
        for field in ("model", "joint_cfns_dsns"):
            torch.testing.assert_close(resumed[field], reference[field], rtol=0, atol=0)
        for field in ("scores", "masks"):
            torch.testing.assert_close(resumed["pruning"][field], reference["pruning"][field],
                                       rtol=0, atol=0)
        for field in ("python", "numpy"):
            self.assertEqual(resumed["rng"][field], reference["rng"][field])
        self.assertTrue(torch.equal(resumed["rng"]["torch"], reference["rng"]["torch"]))
        base = self.read(self.root / "fork/stage_0_checkpoint.pth")
        torch.testing.assert_close(base["model"]["classifier.weight"][:6],
                                   resumed["model"]["classifier.weight"][:6], rtol=0, atol=0)
        b4 = self.read(self.launch("b4", "b4", "--from-shared", str(shared)))
        for i in train.BLOCKS:
            m3, m4 = resumed["pruning"]["masks"][i], b4["pruning"]["masks"][i]
            self.assertEqual((m3.sum().item(), m4.sum().item()), (1920, 1536))
            self.assertTrue(m3[m4].all())
        with self.assertRaises(ValueError):
            self.launch("wrong", "b4", "--from-shared", str(shared), "--seed", "2")
        with self.assertRaises(ValueError):
            self.launch("fork", "b4", "--resume", "auto")
        with self.assertRaises(ValueError):
            self.launch("bad", "b3", "--from-shared", str(shared), "--setting", "9-1")

    def test_boundaries_and_legacy_modes(self):
        with self.assertRaises(Interrupted):
            self.launch("shared", "shared", interrupt=(0, 4))
        shared = self.launch("shared", "shared", "--resume", "auto")
        for mode, width in (("baseline", 3072), ("b1", 2688), ("b2", 2304)):
            self.launch(mode, mode, "--from-shared", str(shared), "--setting", "6-1x4",
                        "--stop-after-stage", "0")
            state = self.read(self.root / mode / "stage_0_checkpoint.pth")
            self.assertEqual(state["pruning"]["width"], width)
            self.assertEqual(state["seen"], train.CATEGORIES[:6])
        with self.assertRaises(Interrupted):
            self.launch("boundary", "b3", interrupt=(0, 7))
        resumed = self.read(self.launch("boundary", "b3", "--resume", "auto"))
        fork = self.read(self.launch("fork", "b3", "--from-shared", str(shared)))
        torch.testing.assert_close(resumed["model"], fork["model"], rtol=0, atol=0)

    def test_worker_prefetch_and_epoch_end(self):
        # Compare to the original shuffle=True order after a mid-epoch restart
        # and a restart immediately after consuming the last full batch.
        ds = train.ConcatDataset([TensorDataset(torch.arange(17))])

        def sequence(n, cursor=None, original=False):
            gen = torch.Generator().manual_seed(5)
            batches = train.ReplayableBatches(ds, 4, gen, cursor)
            options = (dict(shuffle=True, batch_size=4, drop_last=True) if original
                       else dict(batch_sampler=batches))
            loader = train.DataLoader(ds, num_workers=1, persistent_workers=True,
                                      generator=gen, **options)
            result = []
            for _ in range(4):
                for batch, in loader:
                    if not original:
                        batches.consumed += 1
                    result.append(batch.tolist())
                    if len(result) == n:
                        return result, None if original else batches.state_dict()
            self.fail("Too few batches")

        expected, _ = sequence(12, original=True)
        for stop in (6, 8):
            first, cursor = sequence(stop)
            rest, _ = sequence(12 - stop, cursor)
            self.assertEqual(first + rest, expected)

    def test_stage_resume_and_metrics(self):
        reference = self.read(self.launch("ref", "b4"))
        self.launch("split", "b4", "--stop-after-stage", "0")
        actual = self.read(self.launch("split", "b4", "--resume", "auto"))
        torch.testing.assert_close(actual["model"], reference["model"], rtol=0, atol=0)
        path = self.root / "metrics.csv"
        for stage in (0, 1, 1):
            write_metrics(path, stage, [{"stage": stage, "class": "Mean"}])
        self.assertEqual(len(path.read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
