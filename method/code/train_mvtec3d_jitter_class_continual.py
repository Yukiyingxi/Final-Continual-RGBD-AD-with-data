"""Replay-free MVTec3D or EyeCandies continual training with class decoupling.

Stage 0 is trained from random bottleneck/decoder/classifier initialisation on
the base split. Incremental stages use the same shared model and a
single fixed ten-way classifier. Old examples or per-example features are
never stored. Compact aggregate CFNS/DSNS bases constrain only cumulative
updates of the shared anomaly branch by hard projection or a soft penalty.
Old classifier rows are restored after
each optimiser step while the new row and shared representation learn the
current object.

The supported protocols are 10-0, 9-1, 6-4 and 6-1x4. The 6-1x4 protocol is
the retained, experimentally verified configuration; the other protocols use
the same model and hyperparameters and are provided as reproducible settings.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader

from dataset_rgbd_xyz import build_category_datasets
from joint_cfns_dsns_v2 import JointCFNSDSNS
from models import vit_encoder
from models.uad_jitter_class import DinomalyRGBDJitterClass
from models.vision_transformer import BinaryQKLinear, Block as VitBlock, LinearAttention2
from optimizers import StableAdamW
from stage_visuals import StageVisuals
from taylor_channels import BLOCKS, KEEP, TaylorScores, compact_decoder
from training_state import (
    ReplayableBatches, atomic_file, load_run, restore_rng, rng_state,
    save_state, training_config, write_metrics,
)
from utils import (
    WarmupCosineScheduler,
    cal_anomaly_maps,
    compute_pro,
    get_gaussian_kernel,
    global_cosine_hm_percent,
)


CATEGORIES = [
    "bagel", "cable_gland", "carrot", "cookie", "dowel", "foam",
    "peach", "potato", "rope", "tire",
]
DATASETS = {
    "mvtec3d": tuple(CATEGORIES),
    "eyecandies": (
        "CandyCane", "ChocolateCookie", "ChocolatePraline", "Confetto", "GummyBear",
        "HazelnutTruffle", "LicoriceSandwich", "Lollipop", "Marshmallow", "PeppermintCandy",
    ),
}
# The two datasets have disjoint names. Each run uses its own ten classifier rows.
CLASS_TO_INDEX = {name: i for names in DATASETS.values() for i, name in enumerate(names)}
BINARY_QK_BLOCKS = range(1, 7)  # zero-based, independent of the MLP pruning schedule


def categories_for(dataset="mvtec3d"):
    return list(DATASETS[dataset])


def tasks_for(setting, dataset="mvtec3d"):
    names = categories_for(dataset)
    return {
        "10-0": [names],
        "9-1": [names[:9], names[9:]],
        "6-4": [names[:6], names[6:]],
        "6-1x4": [names[:6], *[[name] for name in names[6:]]],
    }[setting]


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def logger_for(output: Path) -> logging.Logger:
    output.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(str(output))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(output / "train.log")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def make_sets(args, categories, phase):
    source = getattr(args, "dataset", "mvtec3d")
    unknown = set(categories).difference(DATASETS[source])
    if unknown:
        raise ValueError(f"Unexpected categories for {source}: {sorted(unknown)}")
    datasets = build_category_datasets(
        args.data_path, categories, phase, args.image_size, args.crop_size
    )
    for category, dataset in zip(categories, datasets):
        if source == "eyecandies":
            labels = {item[3] for item in dataset.samples}
            if labels != ({0} if phase == "train" else {0, 1}):
                raise ValueError(f"Unexpected labels for {category}/{phase}: {labels}")
        dataset.class_index = CLASS_TO_INDEX[category]
    return datasets


def build_model(args, device, pruning=None):
    binary_qk = getattr(args, "binary_qk", False)
    kernel = getattr(args, "w1_train_kernel", "qat")
    if kernel != "qat" and not binary_qk:
        raise ValueError("Packed training requires --binary-qk")
    if binary_qk:
        mode = args.prune_mode or "baseline"
        if mode != "baseline" and not (mode == "b4" and args.regularization == "soft" and kernel == "qat"):
            raise ValueError("Binary QK supports dense controls or B4 with soft regularization and QAT")
        widths = (3072, KEEP["b4"]) if mode == "b4" else (3072,)
        if pruning and (pruning["mode"] != mode or pruning["width"] not in widths):
            raise ValueError("Incompatible binary QK checkpoint topology")
    encoder = vit_encoder.load(args.backbone)
    if "base" not in args.backbone:
        raise ValueError("The audited configuration requires DINOv2 ViT-B/14")
    embed_dim, num_heads = 768, 12
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    bottleneck = nn.ModuleList([
        nn.Sequential(nn.Linear(embed_dim, 256), nn.Dropout(args.dropout)),
        nn.Sequential(
            nn.Linear(256, embed_dim * 4), nn.GELU(), nn.Dropout(args.dropout),
            nn.Linear(embed_dim * 4, embed_dim), nn.Dropout(args.dropout),
        ),
    ])
    # Only the legacy control starts narrow. All Taylor modes start dense.
    if pruning is None:
        width = 2304 if args.prune_mode == "scratch2304" else 3072
        pruning = {"mode": args.prune_mode, "width": width}
    decoder = nn.ModuleList([
        VitBlock(
            dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=pruning["width"] / embed_dim if i in BLOCKS else 4.0,
            qkv_bias=True,
            norm_layer=lambda dim: nn.LayerNorm(dim, eps=1e-8),
            attn=partial(LinearAttention2, eps=args.linear_attention_eps,
                         binary_qk=binary_qk and i in BINARY_QK_BLOCKS),
        )
        for i in range(8)
    ])
    if binary_qk:
        for i in BINARY_QK_BLOCKS:
            decoder[i].attn.qkv.w1_kernel = kernel
    model = DinomalyRGBDJitterClass(
        encoder=encoder,
        bottleneck=bottleneck,
        decoder=decoder,
        embed_dim=embed_dim,
        num_classes=len(DATASETS[getattr(args, "dataset", "mvtec3d")]),
        feature_jitter_scale=args.feature_jitter_scale,
        feature_jitter_prob=args.feature_jitter_prob,
        target_layers=list(range(2, 10)),
        fuse_layer_encoder=groups,
        fuse_layer_decoder=groups,
        add_class_token_weight=-1.0,
        norm_encoder_token=True,
        rgb_ratio=0.5,
    )
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    model.init_weights()
    model.pruning = pruning
    return model.to(device)


def count_classifier_heads(model: nn.Module) -> int:
    return sum(
        1 for name, module in model.named_modules()
        if name == "classifier" and isinstance(module, nn.Linear)
    )


def configure_base_trainability(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = []
    for root in (model.bottleneck, model.decoder, model.classifier):
        for parameter in root.parameters():
            parameter.requires_grad_(True)
            trainable.append(parameter)
    return trainable


def configure_continual_trainability(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = []
    for root in (model.bottleneck, model.decoder):
        for module in root.modules():
            if isinstance(module, nn.Linear):
                module.weight.requires_grad_(True)
                trainable.append(module.weight)
    model.classifier.weight.requires_grad_(True)
    trainable.append(model.classifier.weight)
    return trainable


def local_classification_loss(logits, labels, seen):
    active = torch.tensor([CLASS_TO_INDEX[name] for name in seen], device=logits.device)
    local_targets = torch.empty_like(labels)
    for local_index, global_index in enumerate(active.tolist()):
        local_targets[labels == global_index] = local_index
    if not torch.isin(labels, active).all():
        raise AssertionError("batch contains a label outside the active class set")
    return F.cross_entropy(logits.index_select(1, active), local_targets)


def compute_loss(model, image, labels, seen, iteration, args, disable_jitter=False):
    output = model(image, disable_jitter=disable_jitter)
    hard_fraction = min(0.9 * iteration / 1000.0, 0.9)
    reconstruction = global_cosine_hm_percent(
        output["en"], output["de"], p=hard_fraction, factor=0.1
    )
    classification = local_classification_loss(output["class_logits"], labels, seen)
    total = reconstruction + args.class_loss_weight * classification
    return total, reconstruction, classification, output


def build_optimizer(parameters, args, total_iters):
    optimizer = StableAdamW(
        parameters,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-4,
        amsgrad=False,
        eps=1e-10,
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        final_ratio=0.1,
        total_epochs=max(1, total_iters),
        warmup_epochs=min(100, max(1, total_iters // 10)),
    )
    return optimizer, scheduler


def train_stage(model, parameters, bank, datasets, current, seen, stage, total_iters,
                args, logger, resume=None):
    generator = torch.Generator().manual_seed(args.seed + stage * 997)
    dataset = ConcatDataset(datasets)
    batches = ReplayableBatches(dataset, args.batch_size, generator,
                                resume["cursor"] if resume else None)
    loader = DataLoader(
        dataset, batch_sampler=batches, generator=generator,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
    )
    optimizer, scheduler = build_optimizer(parameters, args, total_iters)
    prune = stage == 0 and (args.prune_mode in KEEP or args.prune_mode == "shared")
    soft = stage > 0 and args.regularization == "soft"
    classifier_anchor = model.classifier.weight.detach().clone()
    protected = torch.ones(model.classifier.out_features, dtype=torch.bool, device=args.device)
    protected[[CLASS_TO_INDEX[name] for name in current]] = False
    protected_rows = protected.nonzero(as_tuple=True)[0]
    protected_ok = torch.ones((), dtype=torch.bool, device=args.device)
    if stage > 0:
        if bank is None:
            raise AssertionError("incremental stage requires a populated joint null-space bank")
        bank.set_stage_anchor(resume["anchors"] if resume else None)

    iteration = epoch = 0
    maxima = {"cfns_left": 0.0, "cfns_right": 0.0, "dsns_block": 0.0}
    scorer = None
    if resume:
        iteration, epoch = resume["iteration"], resume["epoch"]
        maxima = resume["maxima"]
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        classifier_anchor.copy_(resume["classifier_anchor"])
        if not torch.equal(model.classifier.weight[protected], classifier_anchor[protected]):
            raise ValueError("Protected classifier rows changed before resume")
        if prune and resume["taylor"]:
            scorer = TaylorScores(model.decoder)
            scorer.load_state_dict(resume["taylor"])
        restore_rng(resume["rng"], args.device)
        logger.info("restored stage=%d iteration=%d epoch=%d", stage, iteration, epoch)
        # Drop CPU copies of parameters and optimizer moments before training.
        resume.clear()

    protected_weights = classifier_anchor.index_select(0, protected_rows)

    def snapshot(kind):
        if not protected_ok.item():
            raise AssertionError("Protected classifier rows changed before checkpoint")
        path = Path(args.output_dir) / f"{kind}.pth"
        save_state({
            "kind": kind, "setting": args.setting, "config": training_config(args),
            "stage": stage, "iteration": iteration, "epoch": epoch, "seen": list(seen),
            "model": model.state_dict(), "pruning": model.pruning,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "cursor": batches.state_dict(), "rng": rng_state(args.device),
            "classifier_anchor": classifier_anchor, "maxima": maxima,
            "joint_cfns_dsns": bank.state_dict() if bank else None,
            "anchors": bank.stage_anchors() if bank else None,
            "taylor": scorer.state_dict() if scorer else None,
        }, path)
        logger.info("checkpoint=%s stage=%d iteration=%d", path, stage, iteration)

    def apply_pruning():
        width = KEEP[args.prune_mode]
        scores, masks = scorer.finish(width)
        optimizer.zero_grad(set_to_none=True)
        compact_decoder(model.decoder, masks, optimizer, parameters)
        model.pruning.update(width=width, masks=masks, scores=scores,
                             prune_at=iteration, score_iters=args.score_iters)
        logger.info("Taylor pruning complete at %d, MLP widths=%s",
                    iteration, [b.mlp.fc1.out_features for b in model.decoder])

    if prune and iteration == args.prune_at:
        if args.prune_mode == "shared":
            return maxima
        apply_pruning()
        scorer = None

    while iteration < total_iters:
        model.train()
        for image, _, _, _, labels in loader:
            if prune and iteration == args.prune_at - args.score_iters:
                scorer = TaylorScores(model.decoder)
                logger.info("Taylor scoring on joint loss, iterations %d..%d",
                            iteration + 1, args.prune_at)
            image = image.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True)
            task, reconstruction, classification, output = compute_loss(
                model, image, labels, seen, iteration, args
            )
            optimizer.zero_grad(set_to_none=True)
            # Stage 0 (including Taylor scoring) is identical for both branches.
            reg = bank.soft_regularization_loss(args.lambda_cfns, args.lambda_dsns) if soft else None
            loss = task + reg if soft else task
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, max_norm=0.1)
            optimizer.step()
            with torch.no_grad():
                if protected_rows.numel():
                    model.classifier.weight.index_copy_(0, protected_rows, protected_weights)
            batches.consumed += 1
            iteration += 1
            audit = iteration == 1 or iteration % args.log_every == 0 or iteration == total_iters
            if stage > 0 and not soft:
                diagnostics = bank.hard_project_parameters(compute_diagnostics=audit)
            # Check every step, synchronizing the result only at audit boundaries.
            if protected_rows.numel():
                actual = model.classifier.weight.detach().index_select(0, protected_rows)
                protected_ok.logical_and_((actual == protected_weights).all())
            scheduler.step()
            if audit:
                left = right = dsns = 0.0
                if soft:
                    # Same post-update diagnostics as exp-A_reg, without modifying weights.
                    with torch.no_grad():
                        _, summary = bank.soft_regularization_loss(
                            args.lambda_cfns, args.lambda_dsns, compute_diagnostics=True
                        )
                    layers = summary["layers"].values()
                    left = max(item["cfns_left_ratio"] for item in layers)
                    right = max(item["cfns_right_ratio"] for item in layers)
                    dsns = max(item["dsns_ratio"] for item in layers)
                    logger.info(
                        "soft stage=%d step=%d task=%.6f reg=%.6e post_cfns=%.6e post_dsns=%.6e",
                        stage, iteration, task.detach(), reg.detach(),
                        summary["cfns_loss"], summary["dsns_loss"],
                    )
                elif stage > 0:
                    left = max((item["cfns_left_residual"] for item in diagnostics.values()), default=0.0)
                    right = max((item["cfns_right_residual"] for item in diagnostics.values()), default=0.0)
                    dsns = max((item["dsns_block_residual"] for item in diagnostics.values()), default=0.0)
                maxima["cfns_left"] = max(maxima["cfns_left"], left)
                maxima["cfns_right"] = max(maxima["cfns_right"], right)
                maxima["dsns_block"] = max(maxima["dsns_block"], dsns)
                ratio = float(output["jitter_rms"] / output["feature_rms"].clamp_min(1e-12))
                logger.info(
                    "stage=%d epoch=%d iter=%d/%d total=%.5f recon=%.5f cls=%.5f "
                    "jitter_ratio=%.4f cfns_l=%.2e cfns_r=%.2e dsns=%.2e",
                    stage, epoch, iteration, total_iters, loss, reconstruction,
                    classification, ratio, left, right, dsns,
                )
                if not protected_ok.item():
                    raise AssertionError("Protected classifier rows changed")
            del output, loss, task, reg, reconstruction, classification

            if prune and iteration == args.prune_at - args.score_iters:
                snapshot("pre_score")
            elif prune and iteration == args.prune_at:
                snapshot("pre_prune")
                if args.prune_mode == "shared":
                    return maxima
                apply_pruning()
                scorer = None
            elif iteration == total_iters or (args.save_every and iteration % args.save_every == 0):
                snapshot("latest")
            if iteration >= total_iters:
                break
        epoch += 1
    return maxima


def collect_bank(model, bank, datasets, seen, args, logger):
    generator = torch.Generator().manual_seed(args.seed + 1009 * len(seen))
    loader = DataLoader(
        ConcatDataset(datasets),
        batch_size=args.collect_batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.workers,
        pin_memory=True,
    )
    model.eval()
    bank.begin_collection()
    for batch_index, (image, _, _, _, labels) in enumerate(loader):
        model.zero_grad(set_to_none=True)
        image = image.to(args.device, non_blocking=True)
        labels = labels.to(args.device, non_blocking=True)
        loss, reconstruction, classification, _ = compute_loss(
            model, image, labels, seen, 1000, args, disable_jitter=True
        )
        loss.backward()
        if batch_index == 0 or (batch_index + 1) % 4 == 0:
            logger.info(
                "collect seen=%d batch=%d/%d recon=%.5f cls=%.5f",
                len(seen), batch_index + 1, args.collect_batches,
                reconstruction, classification,
            )
        if batch_index + 1 >= args.collect_batches:
            break
    model.zero_grad(set_to_none=True)
    summary = bank.end_collection()
    torch.cuda.empty_cache()
    return summary


@torch.no_grad()
def evaluate(model, datasets, categories, seen, args, stage, output_dir, logger, pack_qk=False):
    """Pack once per stage. Deployment comparisons pass their own prepared models."""
    model.eval()
    original = []
    try:
        if pack_qk:
            from packed_qk import PackedQKV
            for i in BINARY_QK_BLOCKS:
                attn = model.decoder[i].attn
                original.append((attn, attn.qkv))
                attn.qkv = PackedQKV.convert(attn.qkv, "sign")
            logger.info("stage=%d QK inference=W1A32 kernel=sign blocks=2-7", stage)
        return _evaluate(model, datasets, categories, seen, args, stage, output_dir, logger)
    finally:
        # Bank collection needs the same trainable QAT modules and hooks, even in eval mode.
        for attn, qkv in original:
            attn.qkv = qkv


def _evaluate(model, datasets, categories, seen, args, stage, output_dir, logger):
    visuals = None
    # Deployment benchmark calls do not have a training output directory.
    if (getattr(args, "setting", None) == "6-1x4" and 1 <= stage <= 4
            and getattr(args, "output_dir", None) and output_dir == Path(args.output_dir)):
        visuals = StageVisuals(output_dir, stage)
        class_names = {CLASS_TO_INDEX[name]: name for name in seen}
    gaussian = get_gaussian_kernel(kernel_size=5, sigma=4).to(args.device)
    active = torch.tensor([CLASS_TO_INDEX[name] for name in seen], device=args.device)
    rows = []
    for category, dataset in zip(categories, datasets):
        loader = DataLoader(
            dataset, batch_size=args.eval_batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True,
        )
        gt_px, pred_px, gt_im, pred_im = [], [], [], []
        correct = total = 0
        for inputs, mask, label, paths, class_index in loader:
            image = inputs.to(args.device, non_blocking=True)
            output = model(image, disable_jitter=True)
            anomaly = cal_anomaly_maps(output["en"], output["de"], image.shape[-1])[0]
            if args.metric_size:
                anomaly = F.interpolate(
                    anomaly, (args.metric_size, args.metric_size),
                    mode="bilinear", align_corners=False,
                )
                mask = F.interpolate(mask, (args.metric_size, args.metric_size), mode="nearest")
            anomaly = gaussian(anomaly)
            flat = anomaly.flatten(1)
            count = max(1, int(flat.shape[1] * args.top_ratio))
            image_score = torch.topk(flat, count, dim=1).values.mean(1)
            predicted = active[output["class_logits"].index_select(1, active).argmax(1)].cpu()
            correct += int((predicted == class_index).sum())
            total += class_index.numel()
            gt_px.append(mask[:, 0].numpy().astype(np.uint8))
            pred_px.append(anomaly[:, 0].cpu().numpy())
            gt_im.append(label.numpy())
            pred_im.append(image_score.cpu().numpy())
            if visuals is not None:
                visuals.collect(inputs, paths, [class_names[i] for i in predicted.tolist()], mask.shape[-2:])

        true_px, score_px = np.concatenate(gt_px), np.concatenate(pred_px)
        true_im, score_im = np.concatenate(gt_im), np.concatenate(pred_im)
        if visuals is not None:
            visuals.save_class(category, true_px, score_px, true_im, score_im)
        row = {
            "stage": stage,
            "class": category,
            "i_auroc": roc_auc_score(true_im, score_im),
            "i_aupr": average_precision_score(true_im, score_im),
            "p_auroc": roc_auc_score(true_px.ravel(), score_px.ravel()),
            "p_aupr": average_precision_score(true_px.ravel(), score_px.ravel()),
            "aupro": compute_pro(true_px, score_px),
            "class_acc": correct / max(1, total),
        }
        rows.append(row)
        logger.info(
            "eval stage=%d %s I=%.4f P=%.4f AUPRO=%.4f cls=%.4f",
            stage, category, row["i_auroc"], row["p_auroc"], row["aupro"], row["class_acc"],
        )
    mean = {"stage": stage, "class": "Mean"}
    for key in ("i_auroc", "i_aupr", "p_auroc", "p_aupr", "aupro", "class_acc"):
        mean[key] = float(np.mean([row[key] for row in rows]))
    rows.append(mean)
    logger.info(
        "eval stage=%d Mean I=%.4f P=%.4f AUPRO=%.4f cls=%.4f",
        stage, mean["i_auroc"], mean["p_auroc"], mean["aupro"], mean["class_acc"],
    )
    if visuals is not None:
        visuals.finish()
        logger.info("eval stage=%d saved %d visualizations under %s", stage, len(visuals.rows), visuals.root)
    write_metrics(output_dir / "metrics.csv", stage, rows)
    return rows


def save_checkpoint(model, bank, stage, seen, output_dir, diagnostics, args, tasks):
    path = output_dir / f"stage_{stage}_checkpoint.pth"
    save_state({
        "kind": "stage", "config": training_config(args), "rng": rng_state(args.device),
        "model": model.state_dict(),
        "pruning": model.pruning,
        "joint_cfns_dsns": bank.state_dict(),
        "setting": args.setting,
        "tasks": tasks,
        "stage": stage,
        "seen": list(seen),
        "diagnostics": diagnostics,
        "classifier_heads": count_classifier_heads(model),
        "replay_samples": 0,
        "per_example_features_saved": 0,
        "feature_jitter": {
            "scale": model.feature_jitter_scale,
            "prob": model.feature_jitter_prob,
        },
        "ibfm": False,
    }, path)
    return path


def build_bank(model, args):
    return JointCFNSDSNS(
        model,
        cfns_energy=args.cfns_energy, cfns_rank=args.cfns_rank,
        cfns_rows=args.cfns_rows, dsns_energy=args.dsns_energy,
        dsns_rank=args.dsns_rank, dsns_rows=args.dsns_rows,
        rows_per_call=args.rows_per_call, seed=args.seed,
        exclude_prefixes=("encoder.", "classifier."),
    )


def main(args):
    setup_seed(args.seed)
    args.device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    categories = categories_for(args.dataset)
    tasks = tasks_for(args.setting, args.dataset)
    if args.data_path is None:
        args.data_path = (str(Path(__file__).resolve().parents[2] / "data/EyeCandies-processed")
                          if args.dataset == "eyecandies" else "/root/autodl-tmp/MVTec3D-dinomaly2-processed")
    output_dir = Path(args.output_dir)
    if args.regularization == "soft":
        weights = (args.lambda_cfns, args.lambda_dsns)
        if not all(math.isfinite(w) and w >= 0 for w in weights) or not any(weights):
            raise ValueError("Soft weights must be finite, nonnegative and not both zero")
    state = load_run(args, tasks)
    if args.w1_train_kernel != "qat":
        if args.device.type != "cuda":
            raise RuntimeError("Packed Q/K training requires CUDA and Triton")
        import w1_triton  # Fail before creating run metadata if Triton is missing.
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.prune_mode in KEEP or args.prune_mode == "shared":
        if not 0 < args.score_iters <= args.prune_at < args.base_iters:
            raise ValueError("Expected 0 < score-iters <= prune-at < base-iters")
    if args.save_every < 0 or args.log_every <= 0:
        raise ValueError("Invalid checkpoint or log interval")
    logger = logger_for(output_dir)
    logger.info("dataset=%s root=%s tasks=%s", args.dataset, args.data_path, tasks)
    if args.regularization == "soft":
        logger.info("incremental regularization=soft lambda_cfns=%g lambda_dsns=%g hard_projection=off",
                    args.lambda_cfns, args.lambda_dsns)
    if args.resume and state is None:
        logger.warning("Interrupted before the first checkpoint. Restarting at step zero.")
    pruning = state["pruning"] if state else None
    start_stage = 0
    if state:
        start_stage = state["stage"] + int(state.get("kind", "stage") == "stage")
        if args.from_shared:
            logger.info("forked from shared prefix at step %d", state["iteration"])
        logger.info("loaded=%s next_stage=%d", args.from_b4_stage0 or args.from_shared or args.resume, start_stage)
        if not args.from_b4_stage0 and (start_stage >= len(tasks) or 0 <= args.stop_after_stage < start_stage or
                (args.prune_mode == "shared" and state.get("kind") == "pre_prune")):
            logger.info("Requested training already complete")
            return
    if not (output_dir / "args.json").exists():
        with atomic_file(output_dir / "args.json", mode="w") as handle:
            json.dump({
                **vars(args), "device": str(args.device), "tasks": tasks,
                "classifier_restore": "stage_anchor_index_copy_checked_v1",
                "fusion": {"rgb": 0.5, "depth": 0.5},
                "replay_samples": 0, "ibfm": False,
            }, handle, indent=2)

    model = build_model(args, args.device, pruning)
    logger.info("prune_mode=%s initial MLP widths=%s", args.prune_mode,
                [b.mlp.fc1.out_features for b in model.decoder])
    if args.binary_qk:
        blocks = [i + 1 for i, b in enumerate(model.decoder)
                  if isinstance(b.attn.qkv, BinaryQKLinear)]
        if blocks != [i + 1 for i in BINARY_QK_BLOCKS] or any(
                b.mlp.fc1.out_features != b.mlp.fc2.in_features or
                b.mlp.fc1.out_features != (model.pruning["width"] if i in BLOCKS else 3072)
                for i, b in enumerate(model.decoder)):
            raise AssertionError("Unexpected binary QK blocks or MLP widths")
        logger.info("binary_qk blocks=%s (1-based) scale=row_absmean STE=clipped kernel=%s",
                    blocks, args.w1_train_kernel)
    if count_classifier_heads(model) != 1:
        raise AssertionError("the protocol requires exactly one classifier head")

    seen = [name for task in tasks[:start_stage] for name in task]
    bank = None
    if state:
        model.load_state_dict(state.pop("model"), strict=True)
        if state["joint_cfns_dsns"] is not None:
            configure_continual_trainability(model)
            bank = build_bank(model, args)
            bank.load_state_dict(state.pop("joint_cfns_dsns"))
        if state.get("kind", "stage") == "stage":
            if "rng" in state:
                restore_rng(state["rng"], args.device)
            else:
                logger.warning("Legacy stage checkpoint lacks RNG state")
            if args.from_b4_stage0:
                # Retain only Stage 0 rows for forgetting metrics and create an
                # independent resume point before the first incremental update.
                write_metrics(output_dir / "metrics.csv", 0, state["base_metrics"])
                path = save_checkpoint(model, bank, 0, seen, output_dir, state["diagnostics"], args, tasks)
                logger.info("imported B4 stage=0 saved=%s", path)
                if len(tasks) == 1 or args.stop_after_stage == 0:
                    return
            state = None

    all_test = None if args.prune_mode == "shared" else make_sets(args, categories, "test")
    for stage in range(start_stage, len(tasks)):
        current = tasks[stage]
        seen.extend(current)
        train_sets = make_sets(args, current, "train")
        total_iters = args.base_iters if stage == 0 else args.incremental_iters

        if stage == 0:
            parameters = configure_base_trainability(model)
        else:
            parameters = configure_continual_trainability(model)
        logger.info(
            "begin stage=%d current=%s seen=%s iters=%d trainable=%d jitter=%.1f@%.2f cls_w=%.3f",
            stage, current, seen, total_iters, sum(p.numel() for p in parameters),
            args.feature_jitter_scale, args.feature_jitter_prob, args.class_loss_weight,
        )
        projection_diagnostics = train_stage(
            model, parameters, bank, train_sets, current, seen,
            stage, total_iters, args, logger, resume=state,
        )
        state = None
        if args.prune_mode == "shared":
            return

        if args.prune_mode in KEEP and model.pruning["width"] != KEEP[args.prune_mode]:
            raise RuntimeError("Taylor pruning did not complete before evaluation")
        seen_test = [all_test[CLASS_TO_INDEX[name]] for name in seen]
        evaluate(model, seen_test, seen, seen, args, stage, output_dir, logger, args.binary_qk)

        configure_continual_trainability(model)
        if bank is None:
            bank = build_bank(model, args)
        summary = collect_bank(model, bank, train_sets, seen, args, logger)
        ranks = [
            value["cfns_input_rank"] + value["cfns_error_rank"]
            + value["dsns_input_rank"] + value["dsns_output_rank"]
            for value in summary.values()
        ]
        diagnostics = {
            **projection_diagnostics,
            "joint_storage_bytes": bank.storage_bytes(),
            "mean_total_rank": float(np.mean(ranks)),
            "projected_layers": bank.layer_count,
            "classifier_heads": count_classifier_heads(model),
            "replay_samples": 0,
        }
        path = save_checkpoint(
            model, bank, stage, seen, output_dir, diagnostics,
            args, tasks,
        )
        (output_dir / "latest.pth").unlink(missing_ok=True)
        logger.info("saved=%s diagnostics=%s", path, diagnostics)

        if args.stop_after_stage >= 0 and stage >= args.stop_after_stage:
            break


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--setting", choices=("10-0", "9-1", "6-4", "6-1x4"), default="6-1x4",
        help="continual class split; 6-1x4 is the verified configuration",
    )
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="mvtec3d")
    parser.add_argument("--data-path", help="Root of the selected processed RGB-D dataset")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--backbone", default="dinov2reg_vit_base_14")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--crop-size", type=int, default=392)
    parser.add_argument("--metric-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--collect-batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base-iters", type=int, default=40000)
    parser.add_argument("--binary-qk", action="store_true",
                        help="Binarize decoder Q/K in blocks 2-7, with dense or B4 soft MLPs")
    parser.add_argument("--w1-train-kernel", choices=("qat", "dot", "sign"), default="qat",
                        help="Q/K forward and input gradient backend (dot/sign need CUDA FP32)")
    parser.add_argument("--prune-mode", choices=("baseline", *KEEP, "shared", "scratch2304"),
                        help="shared stops immediately before Taylor compaction")
    parser.add_argument("--prune-at", type=int, default=32000)
    parser.add_argument("--score-iters", type=int, default=2000)
    parser.add_argument("--incremental-iters", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--linear-attention-eps", type=float, default=1e-8)
    parser.add_argument("--class-loss-weight", type=float, default=1.0)
    parser.add_argument("--feature-jitter-scale", type=float, default=20.0)
    parser.add_argument("--feature-jitter-prob", type=float, default=1.0)
    parser.add_argument("--top-ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--cfns-energy", type=float, default=0.995)
    parser.add_argument("--regularization", choices=("hard", "soft"), default="hard")
    parser.add_argument("--lambda-cfns", type=float, default=3000.0)
    parser.add_argument("--lambda-dsns", type=float, default=1e6)
    parser.add_argument("--cfns-rank", type=int, default=128)
    parser.add_argument("--cfns-rows", type=int, default=512)
    parser.add_argument("--dsns-energy", type=float, default=0.97)
    parser.add_argument("--dsns-rank", type=int, default=32)
    parser.add_argument("--dsns-rows", type=int, default=128)
    parser.add_argument("--rows-per-call", type=int, default=32)
    parser.add_argument("--collect-batches", type=int, default=16)
    parser.add_argument("--stop-after-stage", type=int, default=-1)
    parser.add_argument("--save-every", type=int, default=1000,
                        help="rolling checkpoint interval, 0 disables periodic saves")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", default="", help="auto or path to a checkpoint of this run")
    source.add_argument("--from-shared", default="", help="fork a dense pre_prune.pth")
    source.add_argument("--from-b4-stage0", default="", help="start soft regularization from a completed B4 Stage 0")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.binary_qk:
        if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("1-bit Q/K evaluation requires CUDA and Triton")
        import packed_qk_triton  # Check the kernel dependency before training.
    main(args)

