"""Run with method/env/bin/python on the server, or --cpu for a synthetic check."""
import argparse
import csv
import logging
import math
import os
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Subset, TensorDataset

import train_mvtec3d_jitter_class_continual as train
from packed_qk import BLOCKS, PackedQKV

CODE = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def choose_device():
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device. Use --cpu for the separate synthetic test.")
    choices = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        if free >= 6 * 2**30:
            choices.append((free / total >= .9, free, i))
    if not choices:
        raise RuntimeError("No visible GPU has 6 GiB available")
    _, free, i = max(choices)
    torch.cuda.set_device(i)
    print(f"cuda:{i} {torch.cuda.get_device_name(i)} free={free/2**30:.1f} GiB", flush=True)
    return f"cuda:{i}"


def sampled_sets(make_sets, args, categories, phase):
    # The first two stages see six base categories and one incremental class.
    result = []
    for ds in make_sets(args, categories[:7], phase):
        if phase == "train":
            result.append(Subset(ds, range(min(4, len(ds)))))
        else:
            normal = next(i for i, sample in enumerate(ds.samples) if not sample[3])
            defect = next(i for i, sample in enumerate(ds.samples)
                          if sample[3] and ds[i][1].any())
            result.append(Subset(ds, [normal, defect]))
    return result


class TinyModel(nn.Module):
    """Use real attention, Taylor MLPs and classifier, with 32-wide synthetic tokens."""
    def __init__(self):
        super().__init__()
        self.pruning = {"mode": "b4", "width": 3072}
        self.feature_jitter_scale = self.feature_jitter_prob = 0.
        self.bottleneck = nn.Linear(32, 32)
        self.decoder = nn.ModuleList([
            train.VitBlock(32, 4, mlp_ratio=96, qkv_bias=True,
                           attn=partial(train.LinearAttention2, eps=1e-8, binary_qk=i in BLOCKS))
            for i in range(8)
        ])
        self.classifier = nn.Linear(32, 10, bias=False)

    def forward(self, image, disable_jitter=False):
        x = self.bottleneck(image)
        for block in self.decoder:
            x = block(x)
        return dict(en=[image.transpose(1, 2).reshape(-1, 32, 4, 4)],
                    de=[x.transpose(1, 2).reshape(-1, 32, 4, 4)],
                    class_logits=self.classifier(x.mean(1)),
                    jitter_rms=x.new_zeros(()), feature_rms=x.new_ones(()))


def synthetic_sets(args, categories, phase):
    result = []
    for name in categories:
        labels = torch.full((4,), train.CLASS_TO_INDEX[name], dtype=torch.long)
        result.append(TensorDataset(torch.randn(4, 16, 32), labels, labels, labels, labels))
    return result


def synthetic_eval(model, datasets, *unused):
    for ds in datasets:
        out = model(ds.tensors[0], disable_jitter=True)
        check(torch.isfinite(out["class_logits"]).all(), "Nonfinite synthetic logits")


def run(args, cpu):
    original_soft = train.JointCFNSDSNS.soft_regularization_loss
    original_forward = PackedQKV.forward
    original_eval = train._evaluate
    stages, penalties, packed = [], [], set()

    def soft(bank, *a, **kw):
        value = original_soft(bank, *a, **kw)
        loss = value[0] if isinstance(value, tuple) else value
        if torch.is_grad_enabled():
            check(loss.requires_grad and torch.isfinite(loss), "Invalid soft loss")
            amount = float(loss.detach())
            loss.register_hook(lambda g: penalties.append(amount * float(g)))
        return value

    def forward(layer, x):
        packed.add(id(layer))
        return original_forward(layer, x)

    def evaluate(model, datasets, categories, seen, options, stage, folder, logger):
        packed.clear()
        check(stage == len(stages) and len(datasets) == len(seen) == 6 + stage,
              "Unexpected evaluation protocol")
        layers = [model.decoder[i].attn.qkv for i in BLOCKS]
        for layer in layers:
            check(isinstance(layer, PackedQKV) and layer.bits.dtype == torch.uint8
                  and layer.kernel == "sign", "Stage evaluation did not select packed sign")
            if cpu:
                layer.kernel = "reference"
        if cpu:
            synthetic_eval(model, datasets)
            rows = []
        else:
            rows = original_eval(model, datasets, categories, seen, options, stage, folder, logger)
            if stage:
                directory = folder / "visualizations" / f"stage_{stage}"
                with (directory / "index.csv").open(encoding="utf8", newline="") as f:
                    previews = list(csv.DictReader(f))
                check(len(previews) == sum(map(len, datasets)) and all(
                    (directory / item[key]).stat().st_size > 0 for item in previews
                    for key in ("panel", "score_map")), "Missing stage visualizations")
                print(f"stage={stage} panels={len(previews)} score_maps={len(previews)}")
            check(len(rows) == len(seen) + 1 and all(
                math.isfinite(float(v)) for row in rows for k, v in row.items()
                if k not in ("class", "stage")), "Invalid evaluation metrics")
        check(packed == {id(q) for q in layers}, "Missing packed Q/K forwards")
        return rows

    def inspect(state, path):
        # Capture checkpoints in memory, without writing multi-GB optimizer states.
        if state["kind"] != "stage":
            return
        stage = state["stage"]
        check(len(packed) == 6 and state["config"]["w1_train_kernel"] == "qat",
              "Missing QAT or packed stage inference")
        p, model = state["pruning"], state["model"]
        check(p["mode"] == "b4" and p["prune_at"] == 3 and p["width"] == 1536,
              "Wrong Taylor schedule")
        for i in range(8):
            key = f"decoder.{i}."
            width = 1536 if i in BLOCKS else 3072
            check(model[key+"mlp.fc1.weight"].shape[0] == width
                  and model[key+"mlp.fc2.weight"].shape[1] == width, "Wrong MLP width")
            if i in BLOCKS:
                qkv = key + "attn.qkv"
                check(model[qkv+".weight"].dtype == torch.float32 and qkv+".bits" not in model,
                      "Missing FP32 master weights")
                check(state["joint_cfns_dsns"]["cfns_input"][qkv]["count"] > 0,
                      "QAT projection missing from bank")
        head = model["classifier.weight"].detach().cpu().clone()
        check(stage == len(stages) and torch.isfinite(head).all(), "Invalid classifier")
        if stage:
            changed = (head != stages[-1]).any(1).nonzero().flatten().tolist()
            check(changed == [6], f"Unexpected classifier changes {changed}")
        stages.append(head)
        print(f"stage={stage} B4=1536x6 packed={len(packed)} master=FP32 bank=ok", flush=True)
        packed.clear()

    with ExitStack() as stack:
        def replace(obj, name, fn):
            stack.enter_context(patch.object(obj, name, fn))

        replace(train, "save_state", inspect)
        replace(train, "logger_for", lambda _: logging.getLogger("smoke_mainline"))
        replace(train, "_evaluate", evaluate)
        replace(PackedQKV, "forward", forward)
        replace(train.JointCFNSDSNS, "soft_regularization_loss", soft)
        stack.enter_context(patch.object(train.JointCFNSDSNS, "hard_project_parameters",
                                         side_effect=AssertionError("Hard projection called")))
        if cpu:
            replace(train, "build_model", lambda *a: TinyModel())
            replace(train, "make_sets", synthetic_sets)
        else:
            replace(train, "make_sets", partial(sampled_sets, train.make_sets))
        train.main(args)
    check(len(stages) == 2 and len(penalties) == args.incremental_iters
          and all(math.isfinite(p) for p in penalties) and max(penalties) > 0,
          f"Missing stages or positive soft gradient contribution: {penalties}")
    print(f"PASS {args.dataset} 6-1x4 QAT+B4+soft reg={max(penalties):.6g} classifier=ok "
          f"inference={'CPU reference (synthetic)' if cpu else 'CUDA sign (real RGB-D)'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--dataset", choices=("mvtec3d", "eyecandies"), default="mvtec3d")
    parser.add_argument("--data-path")
    opts = parser.parse_args()
    if not opts.data_path:
        name = "MVTec3D-processed" if opts.dataset == "mvtec3d" else "EyeCandies-processed"
        opts.data_path = str(CODE.parents[1] / "data" / name)
    os.chdir(CODE)
    torch.set_num_threads(2)
    if not opts.cpu:
        if not Path("backbones/weights/dinov2_vitb14_reg4_pretrain.pth").is_file():
            raise FileNotFoundError("Missing local DINOv2-reg ViT-B/14 checkpoint")
    device = "cpu" if opts.cpu else choose_device()
    with TemporaryDirectory(prefix="rgbd_mainline_") as out:
        # First warmup step has lr=0. Step three backpropagates a nonzero penalty.
        cfg = train.build_parser().parse_args([
            "--output-dir", out, "--dataset", opts.dataset, "--data-path", opts.data_path, "--device", device,
            "--setting", "6-1x4", "--stop-after-stage", "1", "--prune-mode", "b4",
            "--binary-qk", "--w1-train-kernel", "qat", "--regularization", "soft",
            "--lambda-cfns", "3000", "--lambda-dsns", "1000000",
            "--base-iters", "4", "--incremental-iters", "3", "--prune-at", "3",
            "--score-iters", "2", "--batch-size", "2", "--eval-batch-size", "2",
            "--collect-batch-size", "2", "--collect-batches", "1", "--workers", "0",
            "--log-every", "1", "--save-every", "0",
        ])
        run(cfg, opts.cpu)
