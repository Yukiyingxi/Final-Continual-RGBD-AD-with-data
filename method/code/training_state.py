"""Checkpoint and input-order support for the RGB-D continual trainer."""

import csv
import json
import os
import random
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import BatchSampler, RandomSampler


class ReplayableBatches(BatchSampler):
    """Restart at the consumed batch, not the potentially prefetched batch.

    The current dataset has deterministic transforms. Replaying index generation
    alone preserves the original shuffle=True ordering, even with persistent workers.
    """

    def __init__(self, dataset, batch_size, generator, cursor=None):
        super().__init__(RandomSampler(dataset, generator=generator), batch_size, True)
        if not len(self):
            raise ValueError("Training split is smaller than one full batch")
        self.generator = generator
        self.lengths = [len(d) for d in dataset.datasets]
        self.cursor = cursor
        if cursor and (cursor["lengths"] != self.lengths or not 0 <= cursor["batch"] <= len(self)):
            raise ValueError("Dataset lengths or batch cursor changed")

    def __iter__(self):
        # DataLoader draws its worker seed before requesting the first index.
        self.consumed = 0
        if self.cursor:
            self.generator.set_state(self.cursor["epoch_rng"])
            self.consumed = self.cursor["batch"]
            self.cursor = None
        self.epoch_rng = self.generator.get_state()
        yield from islice(super().__iter__(), self.consumed, None)

    def state_dict(self):
        return {"epoch_rng": self.epoch_rng, "batch": self.consumed, "lengths": self.lengths}


def rng_state(device):
    alg, keys, pos, gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (alg, keys.tolist(), pos, gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    if (state["cuda"] is None) != (device.type != "cuda"):
        raise ValueError("Use the same device type as the checkpoint")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


@contextmanager
def atomic_file(path, **kwargs):
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                            delete=False, **kwargs) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.close()
            os.replace(temp, path)
        finally:
            handle.close()
            temp.unlink(missing_ok=True)


def save_state(state, path):
    with atomic_file(path) as handle:
        torch.save(state, handle)


def write_metrics(path, stage, rows):
    # An interruption during basis collection may cause evaluation to be replayed.
    previous = []
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as handle:
            previous = [r for r in csv.DictReader(handle) if int(r["stage"]) < stage]
    with atomic_file(path, mode="w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(previous + rows)


def training_config(args):
    ignored = {"output_dir", "resume", "from_shared", "device", "log_every",
               "save_every", "stop_after_stage", "prune_mode", "setting"}
    return {k: v for k, v in vars(args).items() if k not in ignored}


def latest_checkpoint(folder):
    paths = [folder / name for name in ("pre_score.pth", "pre_prune.pth", "latest.pth")]
    paths.extend(folder.glob("stage_*_checkpoint.pth"))
    return max((p for p in paths if p.is_file()), key=lambda p: p.stat().st_mtime_ns, default=None)


def load_run(args, tasks):
    if args.w1_train_kernel != "qat" and not args.binary_qk:
        raise ValueError("Packed training requires --binary-qk")
    if args.binary_qk:
        if args.prune_mode not in (None, "baseline") or args.from_shared:
            raise ValueError("Binary QK requires --prune-mode baseline and no --from-shared")
        args.prune_mode = "baseline"
    folder = Path(args.output_dir)
    latest = latest_checkpoint(folder)
    previous = folder / "args.json"
    if latest is None and previous.exists() and (args.resume == "auto" or args.from_shared):
        # The process may have died before the first periodic checkpoint.
        saved = json.loads(previous.read_text(encoding="utf-8"))
        saved.setdefault("binary_qk", False)
        saved.setdefault("w1_train_kernel", "qat")
        args.prune_mode = args.prune_mode or saved["prune_mode"]
        options = dict(training_config(args), setting=args.setting, prune_mode=args.prune_mode)
        if any(saved.get(k) != v for k, v in options.items()) or (folder / "metrics.csv").exists():
            raise ValueError("Incomplete run has different settings or existing metrics")
        if args.resume == "auto":
            if saved.get("from_shared"):
                args.from_shared = saved["from_shared"]
                args.resume = ""
            else:
                return None
    if args.resume == "auto":
        path = latest
        if path is None:
            raise FileNotFoundError(f"No checkpoint in {folder}")
    elif args.resume or args.from_shared:
        path = Path(args.resume or args.from_shared)
    else:
        path = None

    if latest or (folder / "metrics.csv").exists() or previous.exists():
        # Permit retrying a failed fork before its first local save.
        retry = args.from_shared and not latest and not (folder / "metrics.csv").exists()
        if not retry and (not args.resume or (latest and path.resolve() != latest.resolve())):
            raise FileExistsError(f"Run already exists. Resume its latest checkpoint or use a new directory: {folder}")
    if path is None:
        args.prune_mode = args.prune_mode or "baseline"
        return None

    state = torch.load(path, map_location="cpu", weights_only=True)
    # A legacy checkpoint has the same QKV shapes, but uses floating-point weights.
    saved_binary = state.get("config", {}).get("binary_qk", False)
    if saved_binary != args.binary_qk:
        raise ValueError("Binary QK mode differs from checkpoint")
    if state.get("config", {}).get("w1_train_kernel", "qat") != args.w1_train_kernel:
        raise ValueError("QK training kernel differs from checkpoint")
    if "config" in state:
        config = training_config(args)
        state["config"].setdefault("binary_qk", False)
        state["config"].setdefault("w1_train_kernel", "qat")
        changed = [k for k, v in config.items() if state["config"].get(k) != v]
        if changed:
            raise ValueError(f"Training options differ from checkpoint: {changed}")
    pruning = state.setdefault("pruning", {"mode": "baseline", "width": 3072})
    if pruning["mode"] == "b3" and pruning["width"] == 2304:
        pruning["mode"] = "scratch2304"  # Legacy narrow-from-start control.
    if args.from_shared:
        if (state.get("kind") != "pre_prune" or state["stage"] != 0 or
                state["iteration"] != args.prune_at or pruning["width"] != 3072 or
                not state["taylor"] or args.prune_mode in (None, "shared", "scratch2304")):
            raise ValueError("Fork requires a dense pre_prune checkpoint and a baseline or Taylor target")
        pruning["mode"] = args.prune_mode
    else:
        if state.get("setting", args.setting) != args.setting:
            raise ValueError("Setting differs from checkpoint")
        if args.prune_mode and args.prune_mode != pruning["mode"]:
            raise ValueError("Pruning mode differs from checkpoint")
        args.prune_mode = pruning["mode"]
    expected = [c for group in tasks[:state["stage"] + 1] for c in group]
    if state["seen"] != expected:
        raise ValueError("Class prefix differs from checkpoint")
    return state
