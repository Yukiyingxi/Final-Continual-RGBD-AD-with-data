"""Export and benchmark dense or B4-pruned QAT checkpoints without training.

Use --runs ../runs/mainline for the combined soft-regularization/B4/QK runs.
"""
import argparse
import copy
import csv
from datetime import datetime
import gc
import json
import logging
import math
from functools import partial
from pathlib import Path
import statistics

import torch
from torch import nn
from torch.nn import functional as F

from packed_qk import BLOCKS, FORMAT, load_into, replace_qkv, restore_artifact, select_kernel, unpack_rows
from taylor_channels import BLOCKS as MLP_BLOCKS, KEEP

CODE = Path(__file__).resolve().parent
FINAL = {"10-0": 0, "9-1": 1, "6-4": 1, "6-1x4": 4}
METRICS = ("i_auroc", "i_aupr", "p_auroc", "p_aupr", "aupro", "class_acc")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


def check_source(state, setting, stage, seen):
    cfg = state["config"]
    pruning = state.get("pruning", {})
    width = {"baseline": 3072, "b4": KEEP["b4"]}.get(pruning.get("mode"))
    if (state.get("kind") != "stage" or state["setting"] != setting or state["stage"] != stage
            or state["seen"] != seen or cfg.get("binary_qk") is not True
            or cfg["backbone"] != "dinov2reg_vit_base_14" or cfg["crop_size"] != 392
            or width is None or pruning.get("width") != width):
        raise ValueError(f"Expected dense or B4 binary QK stage {stage}, {setting}, {seen}")
    for i in range(8):
        prefix = f"decoder.{i}."
        hidden = width if i in MLP_BLOCKS else 3072
        if (state["model"][prefix+"mlp.fc1.weight"].shape != (hidden, 768)
                or state["model"][prefix+"mlp.fc2.weight"].shape != (768, hidden)
                or state["model"][prefix+"attn.qkv.weight"].shape != (2304, 768)):
            raise ValueError(f"Unexpected geometry at block {i+1}")
    return dict(cfg, mlp_width=width)


def architecture(config, *, fp32_control=False):
    """Rebuild the QAT topology or its independent, unpruned FP32 control offline."""
    from dinov2.models.vision_transformer import vit_base
    from models.uad_jitter_class import DinomalyRGBDJitterClass
    from models.vision_transformer import Block, LinearAttention2
    if config["backbone"] != "dinov2reg_vit_base_14" or config["binary_qk"] is not True:
        raise ValueError("Expected I-branch DINOv2-reg ViT-B/14")
    # Original packed artifacts predate the width field and always used dense MLPs.
    width = 3072 if fp32_control else config.get("mlp_width", 3072)
    if width not in (3072, KEEP["b4"]):
        raise ValueError(f"Unsupported decoder MLP width: {width}")
    encoder = vit_base(patch_size=14, img_size=518, block_chunks=0, init_values=1e-8,
                       num_register_tokens=4, interpolate_antialias=False, interpolate_offset=0.1)
    dropout = config["dropout"]
    neck = nn.ModuleList([
        nn.Sequential(nn.Linear(768, 256), nn.Dropout(dropout)),
        nn.Sequential(nn.Linear(256, 3072), nn.GELU(), nn.Dropout(dropout),
                      nn.Linear(3072, 768), nn.Dropout(dropout)),
    ])
    decoder = nn.ModuleList([
        Block(dim=768, num_heads=12, mlp_ratio=width / 768 if i in MLP_BLOCKS else 4., qkv_bias=True,
              norm_layer=partial(nn.LayerNorm, eps=1e-8),
              attn=partial(LinearAttention2, eps=config["linear_attention_eps"],
                           binary_qk=not fp32_control and i in BLOCKS)) for i in range(8)
    ])
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    return DinomalyRGBDJitterClass(
        encoder=encoder, bottleneck=neck, decoder=decoder, embed_dim=768, num_classes=10,
        feature_jitter_scale=config["feature_jitter_scale"],
        feature_jitter_prob=config["feature_jitter_prob"], target_layers=list(range(2, 10)),
        fuse_layer_encoder=groups, fuse_layer_decoder=groups, add_class_token_weight=-1.,
        norm_encoder_token=True, rgb_ratio=.5).requires_grad_(False).eval()


def load_deployment(path, kernel="sign", device="cuda"):
    """Public inference loader. Pass the kernel selected in summary.json."""
    artifact = torch.load(path, weights_only=True, map_location="cpu")
    return restore_artifact(architecture(artifact["config"]), artifact, kernel, device)


def payload(model):
    return sum(t.numel()*t.element_size() for t in model.state_dict().values())


@torch.no_grad()
def export_reload(qat, meta, dest, device, kernel):
    # Compute means on the same device as QAT, preserving its reduction order.
    qat.cpu()
    packed = copy.deepcopy(qat)
    for i in BLOCKS:
        packed.decoder[i].attn.qkv.to(device)
    replace_qkv(packed, kernel)
    packed.cpu()
    size_before, size_after = payload(qat), payload(packed)
    state = packed.state_dict()
    for i in BLOCKS:
        prefix = f"decoder.{i}.attn.qkv."
        if prefix+"weight" in state:
            raise AssertionError("Unpacked master QK weights in inference state")
        for key in ("bits", "scale", "v_weight", "bias"):
            t = state[prefix+key]
            if t.untyped_storage().nbytes() != t.numel()*t.element_size():
                raise AssertionError(f"Unexpected backing storage: {prefix}{key}")
    path = dest / "packed.pth"
    with path.open("xb") as f:
        torch.save(dict(meta, format=FORMAT, blocks=BLOCKS, model=state), f)
    del packed, state
    restored = load_into(copy.deepcopy(qat), path, kernel, "cpu")
    # Verify the reloaded file independently, including V, biases and untouched weights.
    loaded = restored.state_dict()
    for name, tensor in qat.state_dict().items():
        if name in loaded and not torch.equal(tensor, loaded[name]):
            raise AssertionError(f"Unexpected change to {name}")
    raw = compressed = 0
    for i in BLOCKS:
        ref, obj = qat.decoder[i].attn.qkv, restored.decoder[i].attn.qkv
        qk = ref.weight[:2*ref.in_features].to(device)
        scale = qk.abs().mean(1, keepdim=True)
        actual = unpack_rows(obj.bits.to(device), obj.scale.to(device))
        if (not torch.equal(actual, torch.where(qk >= 0, scale, -scale))
                or not torch.equal(ref.weight[2*ref.in_features:], obj.v_weight)):
            raise AssertionError(f"Packed file round-trip failed at layer {i+1}")
        raw += qk.numel()*qk.element_size()
        compressed += obj.bits.numel() + obj.scale.numel()*4
    if size_before-size_after != raw-compressed:
        raise AssertionError("Payload byte accounting failed")
    info = dict(source_model_bytes=size_before, packed_model_bytes=size_after,
                file_bytes=path.stat().st_size, qk_before_bytes=raw, qk_after_bytes=compressed,
                saved_MiB=(raw-compressed)/2**20, model_drop_pct=100*(raw-compressed)/size_before,
                exact_weight_roundtrip=True)
    dump(dest / "storage.json", info)
    print("Storage", info, flush=True)
    return restored, info


@torch.no_grad()
def frozen_dense(qat, packed):
    # Identical effective QAT weights in stock FP32 Linear. No per-call sign/scale work.
    model = copy.deepcopy(qat.cpu())
    for i in BLOCKS:
        layer = packed.decoder[i].attn.qkv
        d = layer.v_weight.size(0)
        dense = nn.Linear(d, 3*d)
        dense.weight.copy_(torch.cat([unpack_rows(layer.bits, layer.scale), layer.v_weight]))
        dense.bias.copy_(layer.bias)
        model.decoder[i].attn.qkv = dense
    return model.eval().requires_grad_(False)


def compare_tensor(stats, name, ref, val, atol, rtol, *, record_only=False):
    if ref.shape != val.shape or not torch.isfinite(ref).all() or not torch.isfinite(val).all():
        raise RuntimeError(f"Shape mismatch or non-finite values in {name}")
    diff = (ref - val).abs()
    if not torch.isfinite(diff).all():
        raise RuntimeError(f"Non-finite difference in {name}")
    worst = float(diff.max())
    stats[name+"_max_abs"] = max(stats.get(name+"_max_abs", 0.), worst)
    failed = int((~torch.isclose(val, ref, atol=atol, rtol=rtol)).sum())
    stats[name+"_elements"] = stats.get(name+"_elements", 0) + ref.numel()
    stats[name+"_failed"] = stats.get(name+"_failed", 0) + failed
    if failed:
        # The largest absolute difference need not be the entry violating allclose.
        excess = diff - (atol + rtol * ref.abs())
        i = excess.argmax()
        if float(excess.flatten()[i]) > stats.get(name+"_worst", {}).get("excess", -math.inf):
            stats[name+"_worst"] = dict(excess=float(excess.flatten()[i]),
                                       ref=float(ref.flatten()[i]), val=float(val.flatten()[i]))
        if not record_only:
            raise RuntimeError(f"{name} mismatch: {failed}/{ref.numel()}, max_abs={worst:.6g}, "
                               f"atol={atol}, rtol={rtol}")
    return failed == 0


def decoder_check(stats, ref, val, atol, rtol, mode):
    """Keep the elementwise audit even when testing each spatial feature as a vector."""
    strict = compare_tensor(stats, "raw", ref, val, atol, rtol, record_only=True)
    # NCHW: bound errors at every pixel independently, including feature magnitude.
    norms = torch.linalg.vector_norm(ref, dim=1)
    errors = torch.linalg.vector_norm(val - ref, dim=1)
    if not torch.isfinite(norms).all() or not torch.isfinite(errors).all():
        raise RuntimeError("Non-finite decoder feature norm")
    bad = int((errors > atol + rtol * norms).sum())
    stats["tokens"] = stats.get("tokens", 0) + norms.numel()
    stats["tokens_failed"] = stats.get("tokens_failed", 0) + bad
    stats["max_ref_l2"] = max(stats.get("max_ref_l2", 0.), float(norms.max()))
    stats["max_error_l2"] = max(stats.get("max_error_l2", 0.), float(errors.max()))
    if mode == "elementwise":
        return strict
    if mode != "token":
        raise ValueError(mode)
    return bad == 0


def maps(out, args, gaussian):
    import train_mvtec3d_jitter_class_continual as train
    anomaly = train.cal_anomaly_maps(out["en"], out["de"], args.crop_size)[0]
    if args.metric_size:
        anomaly = F.interpolate(anomaly, (args.metric_size, args.metric_size),
                                mode="bilinear", align_corners=False)
    heat = gaussian(anomaly)
    flat = heat.flatten(1)
    k = max(1, int(flat.shape[1]*args.top_ratio))
    return heat, flat.topk(k, dim=1).values.mean(1)


@torch.no_grad()
def check_outputs(qat, packed, samples, args, active, opts, decoder_mode):
    import train_mvtec3d_jitter_class_continual as train
    device = args.device
    results = {"samples": len(samples), "class_disagreements": 0, "decoder_check": decoder_mode,
               "decoder_groups": {}, "failures": []}
    qat.to(device)
    packed.to(device)
    gaussian = train.get_gaussian_kernel(kernel_size=5, sigma=4).to(device)
    def check(name, ref, val):
        if not compare_tensor(results, name, ref, val, opts.atol, opts.rtol, record_only=True):
            if name not in results["failures"]:
                results["failures"].append(name)
    # Check all six projections, including a row count not divisible by either tile.
    probe = torch.randn(1, 789, 768, device=device)
    for i in BLOCKS:
        y = qat.decoder[i].attn.qkv(probe)
        z = packed.decoder[i].attn.qkv(probe)
        check("projection_qk", y[..., :1536], z[..., :1536])
        check("projection_v", y[..., 1536:], z[..., 1536:])
    for batch in samples.split(args.eval_batch_size):
        image = batch.to(device)
        a, b = (m(image, disable_jitter=True) for m in (qat, packed))
        if not (len(a["de"]) == len(b["de"]) == len(a["en"]) == len(b["en"]) == 2):
            raise RuntimeError("Unexpected number of feature groups")
        for idx, (left, right) in enumerate(zip(a["de"], b["de"])):
            name = f"decoder_{idx}"
            group = results["decoder_groups"].setdefault(name, {})
            if not decoder_check(group, left, right, opts.atol, opts.rtol, decoder_mode):
                if name not in results["failures"]:
                    results["failures"].append(name)
            results["decoder_max_abs"] = max(results.get("decoder_max_abs", 0.), group["raw_max_abs"])
            # Test each group's actual anomaly signal before interpolation or smoothing.
            check(f"cosine_{idx}", 1 - F.cosine_similarity(a["en"][idx], left, dim=1),
                  1 - F.cosine_similarity(b["en"][idx], right, dim=1))
        check("logits", a["class_logits"], b["class_logits"])
        p, q = (out["class_logits"][:, active].argmax(1) for out in (a, b))
        results["class_disagreements"] += int((p != q).sum())
        ma, sa = maps(a, args, gaussian)
        mb, sb = maps(b, args, gaussian)
        check("heatmap", ma, mb)
        check("score", sa, sb)
    if results["class_disagreements"]:
        results["failures"].append("class_predictions")
    results["decoder_elementwise_passed"] = all(
        group["raw_failed"] == 0 for group in results["decoder_groups"].values())
    return results


def validate_kernels(qat, packed, kernels, examples, args, active, opts, dest, seed_fn):
    # The unpacked control isolates serialization from differences in the GPU reductions.
    checks = {}
    for kernel in ["reference", *kernels]:
        seed_fn(opts.seed)
        select_kernel(packed, kernel)
        mode = "elementwise" if kernel == "reference" else opts.decoder_check
        try:
            report = check_outputs(qat, packed, examples, args, active, opts, mode)
        except Exception as exc:
            report = {"failures": [f"{type(exc).__name__}: {exc}"]}
        finally:
            qat.cpu()
            packed.cpu()
        checks[kernel] = report
        dump(dest / "equivalence.json", checks)
        if report.get("decoder_elementwise_passed") is False:
            print(f"{kernel}: raw decoder elementwise check FAILED (active check: {mode})", flush=True)
        print(kernel, report, flush=True)
    failed = {k: v["failures"] for k, v in checks.items() if v["failures"]}
    if failed:
        raise RuntimeError(f"Validation failed: {failed}. See {dest}/equivalence.json")
    return checks


def test_examples(datasets):
    # Include one good and one defective sample per seen class when available.
    examples = []
    for dataset in datasets:
        for label in (0, 1):
            index = next((j for j, row in enumerate(dataset.samples) if row[3] == label), None)
            if index is not None:
                examples.append(dataset[index][0])
    return torch.stack(examples)


@torch.inference_mode()
def measure(model, x, warmup, steps, projection=False):
    if projection:
        model = model.decoder[BLOCKS[0]].attn.qkv
    kwargs = {} if projection else {"disable_jitter": True}
    model.to(x.device)
    for _ in range(warmup):
        model(x, **kwargs)
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(steps+1)]
    for event in events:
        event.record()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events[0].record()
    for i in range(steps):
        model(x, **kwargs)
        events[i+1].record()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    model.cpu()
    return times, peak


def benchmark(qat, packed, kernels, examples, opts, dest, baseline=None):
    # All controls use exactly the same trained tensors. Move one model at a time.
    frozen = frozen_dense(qat, packed)
    models = {"qat": qat, "frozen_fp32": frozen}
    if baseline is not None:
        models["baseline"] = baseline
    controls = tuple(models)
    models.update({name: packed for name in kernels})
    rounds, summary = [], []
    for scope, batch in ((s, b) for s in ("full", "block2_qkv") for b in opts.batch):
        projection = scope == "block2_qkv"
        if projection:
            x = torch.randn(batch, 789, 768, device="cuda")
        else:
            x = examples[torch.arange(batch) % len(examples)].contiguous().cuda()
        timings = {key: [] for key in models}
        peaks = {key: [] for key in models}
        for trial in range(opts.rounds):
            names = list(models)
            n = trial % len(names)
            for name in names[n:] + names[:n]:
                model = models[name]
                if model is packed:
                    select_kernel(model, name)
                torch.cuda.empty_cache()
                times, peak = measure(model, x, opts.warmup, opts.steps, projection)
                timings[name].extend(times)
                peaks[name].append(peak)
                rounds.append(dict(scope=scope, batch=batch, mode=name, round=trial+1,
                                   mean_ms=statistics.mean(times), peak_bytes=peak))
        del x
        for name, times in timings.items():
            ms, peak = statistics.mean(times), max(peaks[name])
            row = dict(scope=scope, batch=batch, mode=name, mean_batch_ms=ms,
                       pairs_s=None if projection else 1000*batch/ms,
                       median_ms=statistics.median(times), p95_ms=sorted(times)[math.ceil(.95*len(times))-1],
                       peak_allocated_MiB=peak/2**20, samples=len(times))
            for control in controls:
                base = statistics.mean(timings[control])
                row["speedup_vs_"+control] = base / ms
                row["time_drop_pct_vs_"+control] = 100*(1-ms/base)
                row["peak_drop_pct_vs_"+control] = 100*(1-peak/max(peaks[control]))
            summary.append(row)
            print(f"{scope} batch={batch} {name:12} {ms:.3f} ms, {peak/2**20:.2f} MiB, "
                  f"vs QAT {row['time_drop_pct_vs_qat']:+.2f}% time saved", flush=True)
    table(dest/"rounds.csv", rounds)
    table(dest/"efficiency.csv", summary)
    return summary


def evaluate_pair(qat, packed, datasets, seen, args, stage, dest, opts):
    import train_mvtec3d_jitter_class_continual as train
    logger = logging.getLogger("deploy")
    rows = {}
    for name, model in (("qat", qat), ("packed", packed)):
        folder = dest / name
        folder.mkdir()
        model.to(args.device)
        rows[name] = train.evaluate(model, datasets, seen, seen, args, stage, folder, logger)
        model.cpu()
    deltas = []
    for ref, new in zip(rows["qat"], rows["packed"]):
        if ref["class"] != new["class"]:
            raise AssertionError("Class order changed")
        row = {"class": ref["class"]}
        for key in METRICS:
            diff = new[key] - ref[key]
            if not math.isfinite(diff):
                raise RuntimeError(f"Nonfinite metric for {row['class']}/{key}")
            row[key] = diff
        deltas.append(row)
    table(dest/"metric_delta.csv", deltas)
    worst = max(abs(row[k]) for row in deltas for k in METRICS)
    print(f"Max absolute metric delta across classes and mean: {worst:.6g}", flush=True)
    if worst > opts.metric_tol:
        raise RuntimeError(f"Metric delta {worst:.6g} exceeds {opts.metric_tol}. See {dest}/metric_delta.csv")
    return worst


def run_stage(setting, stage, path, dest, opts):
    import train_mvtec3d_jitter_class_continual as train
    state = torch.load(path, map_location="cpu", weights_only=True)
    tr_tasks = train.tasks_for(setting, state.get("config", {}).get("dataset", "mvtec3d"))
    seen = [name for task in tr_tasks[:stage+1] for name in task]
    config = check_source(state, setting, stage, seen)
    tr_args = argparse.Namespace(**dict(config, device=torch.device("cuda:0"),
                                        data_path=str(opts.data), workers=opts.workers))
    kernels = ["sign", "dot"] if opts.kernel == "auto" else [opts.kernel]
    qat = architecture(config)
    qat.load_state_dict(state["model"], strict=True)
    del state
    dest.mkdir()
    fields = ("backbone", "binary_qk", "mlp_width", "dropout", "linear_attention_eps", "feature_jitter_scale",
              "feature_jitter_prob", "image_size", "crop_size", "metric_size", "top_ratio")
    meta = dict(config={k: config[k] for k in fields}, setting=setting, stage=stage, seen=seen)
    packed, storage = export_reload(qat, meta, dest, tr_args.device, kernels[0])
    datasets = train.make_sets(tr_args, seen, "test")
    examples = test_examples(datasets)
    checks = validate_kernels(qat, packed, kernels, examples, tr_args,
                              [train.CLASS_TO_INDEX[c] for c in seen], opts, dest, train.setup_seed)
    baseline = None
    if opts.baseline_runs:
        control_path = (opts.baseline_runs / f"{setting}_seed{opts.seed}" /
                        f"stage_{stage}_checkpoint.pth")
        control = torch.load(control_path, map_location="cpu", weights_only=True)
        if (control.get("kind") != "stage" or control["setting"] != setting
                or control["stage"] != stage or control["seen"] != seen
                or control["pruning"]["mode"] != "baseline"
                or control["pruning"]["width"] != 3072
                or control["config"].get("binary_qk", False)
                or any(control["config"].get(k) != config[k] for k in
                       ("backbone", "crop_size", "linear_attention_eps", "seed"))):
            raise ValueError(f"Incompatible FP32 baseline: {control_path}")
        baseline = architecture(config, fp32_control=True)
        baseline.load_state_dict(control["model"], strict=True)
        del control
    timings = benchmark(qat, packed, kernels, examples, opts, dest, baseline)
    del baseline
    selected = min((r for r in timings if r["scope"] == "full"
                    and r["batch"] == opts.batch[0] and r["mode"] in kernels),
                   key=lambda r: r["mean_batch_ms"])["mode"]
    select_kernel(packed, selected)
    result = dict(setting=setting, stage=stage, kernel=selected, mlp_width=config["mlp_width"],
                  selection_batch=opts.batch[0], smoke=opts.smoke,
                  storage=storage, checks=checks, efficiency=timings,
                  full_metric_max_abs=None)
    if not opts.smoke:
        result["full_metric_max_abs"] = evaluate_pair(
            qat, packed, datasets, seen, tr_args, stage, dest, opts)
    dump(dest/"summary.json", result)
    return result


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=CODE.parent/"runs")
    p.add_argument("--baseline-runs", type=Path,
                   help="optional root containing independently trained <setting>_seedN FP32 folders")
    p.add_argument("--data", type=Path, default=CODE.parents[1]/"data/MVTec3D-processed")
    p.add_argument("--settings", nargs="+", choices=list(FINAL), default=list(FINAL))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--all-stages", action="store_true", help="include intermediate checkpoints for forgetting analysis")
    p.add_argument("--kernel", choices=("auto", "sign", "dot"), default="auto")
    p.add_argument("--decoder-check", choices=("elementwise", "token"), default="elementwise",
                   help="Check raw decoder activations per element or per spatial vector (L2). "
                        "Both modes report elementwise failures and check anomaly maps elementwise.")
    p.add_argument("--smoke", action="store_true", help="short timing and sample checks, skip full metric evaluation")
    p.add_argument("--batch", type=int, nargs="+", default=[1, 16])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--metric-tol", type=float, default=1e-4,
                   help="absolute tolerance in raw metric units, applied per class and mean")
    opts = p.parse_args()
    if min([opts.steps, opts.rounds, opts.warmup, *opts.batch]) < 1 or opts.workers < 0:
        p.error("Invalid timing parameters")
    if any(not math.isfinite(x) or x < 0 for x in (opts.atol, opts.rtol, opts.metric_tol)):
        p.error("Tolerances must be finite and nonnegative")
    if len(set(opts.batch)) != len(opts.batch) or len(set(opts.settings)) != len(opts.settings):
        p.error("Duplicate batch sizes or settings")
    if opts.smoke:
        opts.steps, opts.rounds, opts.warmup = 3, 1, 2
    opts.runs, opts.data = opts.runs.resolve(), opts.data.resolve()
    if opts.baseline_runs:
        opts.baseline_runs = opts.baseline_runs.resolve()
    return opts


def main():
    opts = arguments()
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires a CUDA GPU. No CPU timing fallback.")
    import triton
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    work = []
    for setting in opts.settings:
        last = FINAL[setting]
        for stage in (range(last+1) if opts.all_stages else [last]):
            path = opts.runs / f"binary_qk_{setting}_seed{opts.seed}" / f"stage_{stage}_checkpoint.pth"
            if not path.is_file():
                raise FileNotFoundError(path)
            work.append((setting, stage, path))
    if not opts.data.is_dir():
        raise FileNotFoundError(opts.data)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prefix = "smoke_w1a32_" if opts.smoke else "w1a32_"
    root = opts.runs / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    root.mkdir()
    print("Output:", root, flush=True)
    dump(root/"environment.json", dict(torch=str(torch.__version__), triton=triton.__version__,
         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), tf32=False,
         args={k: str(v) if isinstance(v, Path) else v for k, v in vars(opts).items()}))
    results, failures = [], []
    for setting, stage, path in work:
        dest = root / f"{setting}_stage{stage}"
        print("Processing", path, flush=True)
        try:
            result = run_stage(setting, stage, path, dest, opts)
            for row in result["efficiency"]:
                report = result["checks"].get(row["mode"], {})
                results.append(dict(setting=setting, stage=stage, **row,
                                    decoder_check=report.get("decoder_check"),
                                    decoder_elementwise_passed=report.get("decoder_elementwise_passed"),
                                    selected=row["mode"] == result["kernel"],
                                    full_metric_max_abs=result["full_metric_max_abs"]))
            table(root/"comparison.csv", results)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            failures.append(dict(setting=setting, stage=stage, error=str(exc)))
            dump(root/"failures.json", failures)
        gc.collect()
        torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"{len(failures)} run(s) failed validation or execution. See {root}/failures.json")
    print("SAMPLE CHECKS ONLY" if opts.smoke else "FULL CHECKS PASSED",
          "decoder_check=" + opts.decoder_check, root, flush=True)


if __name__ == "__main__":
    main()
