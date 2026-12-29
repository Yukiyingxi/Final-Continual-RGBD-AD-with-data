"""Compare baseline and B1-B4, or baseline and --binary-qk, at 392x392.

--gpu times FP32 forward passes on synthetic input. Add --train to benchmark
real Stage 0 updates with one cached MVTec3D batch on disposable models.
Neither path modifies checkpoints. Historical times are kept separate.
"""
import argparse
import copy
import gc
import json
from time import perf_counter
import csv
from datetime import datetime
import os
from pathlib import Path
import re
import statistics

CODE = Path(__file__).resolve().parent
SETTINGS = {"10-0": 0, "9-1": 1, "6-4": 1, "6-1x4": 4}
STEP = re.compile(r"stage=(\d+) epoch=\d+ iter=(\d+)/(\d+)")
WIDTHS = {"baseline": 3072, "b1": 2688, "b2": 2304, "b3": 1920, "b4": 1536}
QK_MODES = ("baseline", "binary_qk")
PACKED_MODES = ("dot", "sign")


def hidden_width(mode):
    return 3072 if mode in PACKED_MODES or mode == "binary_qk" else WIDTHS[mode]


def widths(mode):
    return [3072] + [hidden_width(mode)] * 6 + [3072]


def costs(mode):
    _, decoder, full = major_macs(widths(mode))
    # Total registered parameters, including frozen and unused encoder layers.
    # Each dropped channel removes fc1 row + bias and fc2 column.
    removed = 6 * (3072 - hidden_width(mode)) * (2 * 768 + 1)
    return dict(mode=mode, decoder_gflops=decoder * 2 / 1e9,
                full_gflops=full * 2 / 1e9, params_M=(146640640 - removed) / 1e6)


def major_macs(widths):
    # One 392x392 RGB-D pair. Count matmuls/patch conv only, excluding
    # pointwise ops, normalization, softmax, resizing and score postprocessing.
    d, n = 768, 28 * 28 + 1 + 4
    patch = 784 * (14 * 14 * 3) * d
    # _encode_rgbd processes both views through encoder blocks 0..9.
    encoder = 2 * (patch + 10 * (12*n*d*d + 2*n*n*d))
    neck = n * (d*256 + 256*3072 + 3072*d)
    linear = sum(n * (4*d*d + 2*d*w) for w in widths)
    # LinearAttention2: K^T V, Q(K^T V), and the normalization dot product.
    decoder = linear + len(widths) * n*d*(2*(d//12) + 1)
    return linear, decoder, encoder + neck + decoder + d*10


def storage(mode):
    # Payload only, no buffers, optimizer state, alignment or file metadata.
    rows = 6 * 2 * 768
    elements = rows * 768
    dense = round(costs(mode)["params_M"] * 1e6) * 4
    target = elements * 4
    packed = elements // 8 + rows * 4 if mode == "binary_qk" or mode in PACKED_MODES else target
    return dict(fp32_params_MiB=dense / 2**20, qk_rows=rows,
                qk_payload_if_packed_MiB=packed / 2**20,
                params_if_packed_MiB=(dense - target + packed) / 2**20,
                potential_storage_drop_pct=round(100 * (target - packed) / dense, 4))


def history(folder, final_stage):
    log = folder / "train.log"
    if not log.exists():
        return
    times = {}
    start = end = None
    widths = None
    partial = False
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            stamp = datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if "loaded=" in line:
            # Exclude time spent outside this process or in the shared run.
            partial = True
        if "begin stage=0 " in line:
            times.clear()
            start, end = stamp, None
        if "initial MLP widths=" in line:
            widths = list(map(int, re.findall(r"\d+", line.split("MLP widths=")[1])))
        if "Taylor pruning complete" in line and "MLP widths=" in line:
            widths = list(map(int, re.findall(r"\d+", line.split("MLP widths=")[1])))
            times[32000] = stamp
        step = STEP.search(line)
        if step and step[1] == "0":
            times[int(step[2])] = stamp
        if "saved=" in line and f"stage_{final_stage}_checkpoint.pth" in line:
            end = stamp

    def ms(a, b):
        if a in times and b in times and times[b] > times[a]:
            return round(1000 * (times[b] - times[a]).total_seconds() / (b-a), 3)

    row = {"run": folder.name, "widths": str(widths) if widths else "",
           "pre_ms_step": ms(22000, 30000), "score_window_ms_step": ms(30000, 32000),
           "post_ms_step": ms(32000, 40000), "wall_h": None}
    if not partial and start and end and end > start:
        row["wall_h"] = round((end - start).total_seconds()/3600, 3)
        row["stage0_ms_step"] = ms(1000, 40000)
    if row["pre_ms_step"] and row["post_ms_step"]:
        row["post_vs_pre_drop_pct"] = round(100*(1-row["post_ms_step"]/row["pre_ms_step"]), 3)
    metrics = folder / "metrics.csv"
    if metrics.exists():
        with metrics.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["stage"] == str(final_stage) and r["class"] == "Mean":
                    for key in ("i_auroc", "i_aupr", "p_auroc", "p_aupr", "aupro", "class_acc"):
                        if not r.get(key):
                            continue
                        row[key] = round(float(r[key]), 6)
    return row


def qk_history(root, modes=QK_MODES):
    """Pair completed, uninterrupted runs by split. Never use a pruning boundary."""
    rows = []
    for setting, last in SETTINGS.items():
        reference = None
        qat = None
        for mode in modes:
            binary = mode != "baseline"
            parent = root / f"w1train_{mode}" if mode in PACKED_MODES else root
            folder = parent / (("binary_qk_" if binary else "") + setting + "_seed1")
            row = history(folder, last)
            if not row or not (folder / "args.json").is_file():
                print("Missing training log or args:", folder)
                continue
            config = json.loads((folder / "args.json").read_text(encoding="utf-8"))
            if (config.get("binary_qk", False) != binary or config.get("prune_mode") != "baseline"
                    or config.get("w1_train_kernel", "qat") != (mode if mode in PACKED_MODES else "qat")
                    or config.get("setting") != setting or config.get("from_shared")
                    or row["widths"] != str(widths(mode))):
                print("Skipping incompatible run:", folder.name)
                continue
            # No within-run pre/post comparison: QK is active from the first step.
            metrics = ("i_auroc", "i_aupr", "p_auroc", "p_aupr", "aupro", "class_acc")
            result = dict(mode=mode, setting=setting, run=str(folder.relative_to(root)),
                          classifier_restore=config.get("classifier_restore", "legacy_unverified"),
                          stage0_ms_step=row.get("stage0_ms_step"), wall_h=row.get("wall_h"))
            result.update({k: row.get(k) for k in metrics})
            keys = ("backbone", "batch_size", "crop_size", "image_size", "base_iters",
                    "incremental_iters", "workers", "save_every", "seed", "collect_batches",
                    "eval_batch_size", "collect_batch_size", "log_every", "learning_rate",
                    "dropout", "feature_jitter_scale", "feature_jitter_prob", "class_loss_weight",
                    "metric_size", "linear_attention_eps", "tasks", "cfns_energy", "dsns_energy",
                    "cfns_rank", "dsns_rank", "cfns_rows", "dsns_rows", "rows_per_call")
            signature = tuple(config.get(k) for k in keys)
            if not binary:
                reference = signature, result
            elif reference and reference[0] == signature:
                for key in ("stage0_ms_step", "wall_h"):
                    if result[key] and reference[1][key]:
                        result[key + "_drop_pct"] = round(100*(1-result[key]/reference[1][key]), 3)
            if mode == "binary_qk":
                qat = signature, result
            elif mode in PACKED_MODES and qat and qat[0] == signature:
                result["qat_classifier_restore"] = qat[1]["classifier_restore"]
                if result["qat_classifier_restore"] != result["classifier_restore"]:
                    print("Verify classifier restoration before comparing legacy results:", setting)
                for key in metrics:
                    if result[key] is not None and qat[1][key] is not None:
                        result[key + "_delta_pp_vs_qat"] = round(100*(result[key]-qat[1][key]), 4)
                for key in ("stage0_ms_step", "wall_h"):
                    if result[key] and qat[1][key]:
                        result[key + "_drop_pct_vs_qat"] = round(100*(1-result[key]/qat[1][key]), 3)
            rows.append(result)
            print(result)
    return rows


def show_history(root):
    rows = []
    for setting, last in SETTINGS.items():
        for mode in WIDTHS:
            prefix = "" if mode == "baseline" else mode + "_"
            row = history(root / f"{prefix}{setting}_seed1", last)
            if row:
                rows.append(row)
                if prefix and row["widths"] != str(widths(mode)):
                    print("WARNING: Pruned widths not confirmed in", row["run"])
    print("\nTraining logs: 22000-30000 / 30000-32000 / 32000-40000, ms per step.")
    print("wall_h includes evaluation, collection and saves. Forked/resumed wall_h = n/a.")
    print(f"{'run':20} {'pre':>9} {'score':>9} {'post':>9} {'drop%':>9} {'wall_h':>9} {'I-AUROC':>9} {'AUPRO':>9}")
    for r in rows:
        keys = ("pre_ms_step", "score_window_ms_step", "post_ms_step", "post_vs_pre_drop_pct",
                "wall_h", "i_auroc", "aupro")
        print(f"{r['run']:20}", *(f"{r[k] if r.get(k) is not None else 'n/a':>9}" for k in keys))
    if not rows:
        print("No matching logs found under", root)
    return rows


def training_batch(config, batch):
    from train_mvtec3d_jitter_class_continual import CATEGORIES, make_sets
    from torch.utils.data import ConcatDataset, DataLoader
    import torch
    sets = make_sets(config, CATEGORIES, "train")
    loader = DataLoader(ConcatDataset(sets), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(1), drop_last=True)
    image, _, _, _, labels = next(iter(loader))
    return image, labels


def training_steps(model, image, labels, config):
    """Stage 0, 10-0, after the 32k boundary. All classifier rows are active."""
    import torch
    import train_mvtec3d_jitter_class_continual as train
    model.train()
    params = train.configure_base_trainability(model)
    optimizer, scheduler = train.build_optimizer(params, config, 40000)
    # Only the loss schedule is saturated. Optimizer states start fresh.
    iteration = 32000
    while True:
        loss, recon, cls, output = train.compute_loss(
            model, image, labels, train.CATEGORIES, iteration, config)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=0.1)
        optimizer.step()
        scheduler.step()
        iteration += 1
        yield loss.detach()


def measure_train(model, batch, config, args):
    import torch
    model = copy.deepcopy(model).cuda()
    stream = training_steps(model, batch[0].cuda(), batch[1].cuda(), config)
    for _ in range(args.warmup):
        next(stream)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for _ in range(args.steps):
        last = next(stream)
    torch.cuda.synchronize()
    ms = (perf_counter() - start) * 1000 / args.steps
    peak = torch.cuda.max_memory_allocated()
    if not torch.isfinite(last).item():
        raise RuntimeError("Nonfinite training loss")
    stream.close()
    model.zero_grad(set_to_none=True)
    return ms, peak


def measure_forward(model, image, args):
    import torch
    model.cuda()
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(image, disable_jitter=True)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps + 1)]
        for event in events:
            event.record()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        events[0].record()
        for i in range(args.steps):
            model(image, disable_jitter=True)
            events[i + 1].record()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        samples = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    model.cpu()
    return samples, peak


def order(trial, modes=WIDTHS):
    modes = list(modes)
    offset = trial % len(modes)
    rotated = modes[offset:] + modes[:offset]
    return rotated if trial // len(modes) % 2 == 0 else rotated[::-1]


def benchmark(args, dest):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("GPU timing requires a CUDA-enabled environment.")
    os.chdir(CODE)
    if not Path("backbones/weights/dinov2_vitb14_reg4_pretrain.pth").is_file():
        raise SystemExit("Missing local DINOv2 ViT-B/14 reg4 weights")
    from train_mvtec3d_jitter_class_continual import build_model, setup_seed
    gpu = torch.cuda.get_device_name(0)
    if args.w1_train_kernels:
        torch.backends.cuda.matmul.allow_tf32 = False
    print(gpu, "torch", torch.__version__, "CUDA", torch.version.cuda,
          "TF32 matmul", torch.backends.cuda.matmul.allow_tf32)
    config = argparse.Namespace(backbone="dinov2reg_vit_base_14", dropout=0.4,
                                linear_attention_eps=1e-8, feature_jitter_scale=20.,
                                feature_jitter_prob=1., learning_rate=0.002,
                                class_loss_weight=1., image_size=448, crop_size=392,
                                data_path=str(args.data_path))
    models = {}
    for mode in args.modes:
        setup_seed(1)
        config.binary_qk = mode == "binary_qk" or mode in PACKED_MODES
        config.w1_train_kernel = mode if mode in PACKED_MODES else "qat"
        config.prune_mode = "baseline" if config.binary_qk else mode
        model = build_model(config, "cpu", pruning={"mode": config.prune_mode,
                                                    "width": hidden_width(mode)})
        if args.binary_qk:
            from models.vision_transformer import BinaryQKLinear
            blocks = [i + 1 for i, block in enumerate(model.decoder)
                      if isinstance(block.attn.qkv, BinaryQKLinear)]
            if blocks != ([2, 3, 4, 5, 6, 7] if config.binary_qk else []):
                raise RuntimeError(f"{mode}: unexpected binary QK blocks {blocks}")
            if any(model.decoder[i-1].attn.qkv.w1_kernel != config.w1_train_kernel for i in blocks):
                raise RuntimeError(f"{mode}: wrong QK training kernel")
            print(mode, "binary QK blocks:", blocks)
        if [b.mlp.fc1.out_features for b in model.decoder] != widths(mode):
            raise RuntimeError(f"Unexpected {mode} decoder widths")
        actual = sum(p.numel() for p in model.parameters())
        if actual != round(costs(mode)["params_M"] * 1e6):
            raise RuntimeError(f"{mode}: model changed, found {actual} parameters")
        models[mode] = model.eval()

    if not args.w1_train_kernels:
        print("FP32 synthetic forward only, no loading or heatmap postprocessing.")
    results, trials = [], []
    for batch in ([] if args.w1_train_kernels else args.batch):
        setup_seed(1)
        x = torch.randn(batch, 6, 392, 392, device="cuda")
        latency = {mode: [] for mode in models}
        peaks = {mode: [] for mode in models}
        for trial in range(args.rounds):
            for mode in order(trial, models):
                samples, peak = measure_forward(models[mode], x, args)
                peaks[mode].append(peak)
                latency[mode].extend(samples)
                trials.append(dict(phase="infer", mode=mode, batch=batch, trial=trial+1,
                                   mean_ms=statistics.mean(samples), peak_bytes=peak))
                torch.cuda.empty_cache()
        del x
        for mode, samples in latency.items():
            ms = statistics.mean(samples)
            row = dict(mode=mode, batch=batch, n=len(samples), mean_batch_ms=round(ms, 5),
                       median_batch_ms=round(statistics.median(samples), 5),
                       pairs_s=round(1000*batch/ms, 3), peak_allocated_MiB=round(max(peaks[mode])/2**20, 2),
                       latency_drop_pct=round(100*(1-ms/statistics.mean(latency["baseline"])), 3),
                       peak_drop_pct=round(100*(1-max(peaks[mode])/max(peaks["baseline"])), 3),
                       gpu=gpu)
            results.append(row)
            print(row)
    export(dest, "inference.csv", results)
    if args.train:
        print("10-0 Stage 0, final widths, cached training batch, fresh optimizer, no I/O.")
        setup_seed(1)
        batch = training_batch(config, args.train_batch)
        for trial in range(args.rounds):
            for mode in order(trial, models):
                setup_seed(1 + trial)
                config.binary_qk = mode == "binary_qk" or mode in PACKED_MODES
                config.w1_train_kernel = mode if mode in PACKED_MODES else "qat"
                config.prune_mode = "baseline" if config.binary_qk else mode
                ms, peak = measure_train(models[mode], batch, config, args)
                trials.append(dict(phase="train", mode=mode, batch=args.train_batch,
                                   trial=trial+1, mean_ms=ms, peak_bytes=peak))
                print(f"Train round {trial+1} {mode}: {ms:.3f} ms/step, {peak/1e9:.4f} GB")
                gc.collect()
                torch.cuda.empty_cache()
    for row in trials:
        row.update(steps=args.steps, warmup=args.warmup, gpu=gpu, torch=torch.__version__,
                   cuda=torch.version.cuda, tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
    export(dest, "rounds.csv", trials)
    return trials


def summary(trials, modes=WIDTHS):
    rows = []
    for mode in modes:
        row = costs(mode)
        if any(m in PACKED_MODES for m in modes):
            for key in ("decoder_gflops", "full_gflops"):
                row[key + "_dense_equiv"] = row.pop(key)
        if "binary_qk" in modes:
            row.update(storage(mode))
        train = [r for r in trials if r["mode"] == mode and r["phase"] == "train"]
        infer = [r for r in trials if r["mode"] == mode and r["phase"] == "infer" and r["batch"] == 1]
        for group, time_key, peak_key in (
                (train, "train_ms_step", "train_peak_GB"),
                (infer, "infer_ms_image", "infer_peak_GB")):
            row[time_key] = round(statistics.mean(r["mean_ms"] for r in group), 5) if group else None
            row[peak_key] = round(max(r["peak_bytes"] for r in group)/1e9, 7) if group else None
        row["train_batch"] = train[0]["batch"] if train else None
        if train:
            row["train_pairs_s"] = round(1000 * row["train_batch"] / row["train_ms_step"], 3)
        row["infer_batch"] = 1 if infer else None
        if "binary_qk" in modes:
            for key in ("train_ms_step", "train_peak_GB", "infer_ms_image", "infer_peak_GB"):
                if row[key]:
                    base = rows[0][key] if rows else row[key]
                    row[key + "_drop_pct"] = round(100 * (1 - row[key] / base), 3)
                    if mode in PACKED_MODES:
                        qat = next(r[key] for r in rows if r["mode"] == "binary_qk")
                        row[key + "_drop_pct_vs_qat"] = round(100 * (1 - row[key] / qat), 3)
        rows.append(row)
    return rows


def export(folder, name, rows):
    if not rows:
        return
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=CODE.parent / "runs")
    parser.add_argument("--binary-qk", action="store_true",
                        help="compare unpruned FP32 vs runtime QK binarization, blocks 2-7")
    parser.add_argument("--gpu", action="store_true", help="benchmark on first visible GPU")
    parser.add_argument("--w1-train-kernels", choices=PACKED_MODES, nargs="+",
                        help="Include packed training vs FP32 and QAT. Add --train for GPU timing.")
    parser.add_argument("--train", action="store_true", help="also run disposable training steps on GPU")
    parser.add_argument("--train-batch", type=int, default=16)
    parser.add_argument("--data-path", type=Path, default=CODE.parents[1] / "data/MVTec3D-processed")
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=len(WIDTHS))
    options = parser.parse_args()
    options.modes = QK_MODES if options.binary_qk else WIDTHS
    if options.w1_train_kernels:
        options.binary_qk = True
        options.modes = QK_MODES + tuple(dict.fromkeys(options.w1_train_kernels))
        if options.gpu and not options.train:
            parser.error("Use --train for W1 timing or deploy_binary_qk.py for packed inference")
    if min(options.batch + [options.steps, options.warmup, options.rounds, options.train_batch]) < 1:
        parser.error("All timing arguments must be positive")
    root = options.runs.resolve()
    dest = root / ("efficiency_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    options.data_path = options.data_path.resolve()
    print("392x392 per RGB-D pair. Major ops only. 1 MAC = 2 FLOPs. 1 GB = 10^9 bytes.")
    if options.binary_qk:
        print("FLOPs are dense equivalents. Packed payload estimates exclude training master weights.")
        print("Positive drop = saving vs FP32. Columns ending _vs_qat use original QAT as reference.")
        print("Stage 0 log timing: steps 1000-40000. Wall time includes eval, basis collection and saves.")
    export(dest, "training.csv", qk_history(root, options.modes) if options.binary_qk else show_history(root))
    trials = benchmark(options, dest) if options.gpu or options.train else []
    rows = summary(trials, options.modes)
    for row in rows:
        print(row)
    export(dest, "efficiency.csv", rows)
