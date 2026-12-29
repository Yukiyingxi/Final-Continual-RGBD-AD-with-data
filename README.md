# Fixed RGB-D Dinomaly2 Continual Anomaly Detection

This package contains the fixed-fusion RGB-D continual anomaly-detection
method, its tested Python environment, and the processed MVTec3D and
EyeCandies datasets.

The server source directory retains the previously verified checkpoints. The
distributed archive named
`Final-Continual-RGBD-AD-with-data-no-checkpoints.zip` intentionally excludes
the entire `method/checkpoints/` directory. It contains no trained checkpoint
weights and is intended for training from scratch.

No exploratory dynamic-fusion, alternative-head or IBFM implementation is
included.

## Method

- Input: aligned RGB and XYZ. The dataloader renders XYZ online as a replicated
  three-channel depth image.
- Frozen DINOv2 ViT-B/14 RGB/depth encoder.
- Fixed feature fusion: `0.5 RGB + 0.5 depth` at every fused encoder group.
- One shared Dinomaly2 bottleneck/decoder and one fixed ten-output classifier.
- Feature jitter and category-decoupling classification loss during training.
- Replay-free joint CFNS+DSNS consolidation during incremental stages.
- Only compact aggregate null-space bases are stored; no old sample or
  per-example feature is retained.

## Data

Both processed datasets are included:

```text
<package-root>/data/MVTec3D-processed/
<package-root>/data/EyeCandies-processed/
```

The continual scripts use MVTec3D. EyeCandies is included for separate
experiments but is not used by these MVTec3D continual settings.

## Category order and settings

Fixed category order:

```text
bagel, cable_gland, carrot, cookie, dowel, foam,
peach, potato, rope, tire
```

All settings use the same model, optimizer, fusion ratio and losses. Only the
class partition changes:

| Setting | Stage 0 | Incremental stage(s) |
|---|---|---|
| `10-0` | all ten categories | none |
| `9-1` | first nine categories | `tire` |
| `6-4` | first six categories | remaining four together |
| `6-1x4` | first six categories | `peach`, `potato`, `rope`, `tire` one by one |

`6-1x4` is the setting previously trained and verified. The other settings are
runnable definitions; no unrun results are claimed.

## Previously verified `6-1x4` result

The retained source checkpoint produced these stage-4 ten-category macro
means. Checkpoint weights are deliberately not included in this ZIP.

| I-AUROC | P-AUROC | AUPRO | Classification accuracy |
|---:|---:|---:|---:|
| 78.56 | 98.17 | 94.00 | 36.35 |

## I-binary-attention

The launcher defaults to `PRUNE_MODE=baseline BINARY_QK=1`. All eight decoder
MLPs stay at width 3072. Only blocks 2–7 use signed Q/K weights scaled by
the mean absolute weight of each output row. V, biases, output projections,
ELU+1, normalization and the first and last blocks keep their original math.
The optimizer and the G branch's incremental hard projector operate on the
floating-point master weights. The clipped straight-through gradient passes
through for |W| ≤ 1. This simulates binary weights with floating-point GEMM.
It does not pack bits or measure GPU acceleration.

```mermaid
flowchart LR
    X["LayerNorm output"] --> QK["Q/K projections with scaled sign weights"]
    X --> V["Full-precision V projection"]
    QK --> F["ELU + 1"]
    F --> A["Normalized linear attention"]
    V --> A
    A --> O["Full-precision output projection"]
```

```bash
# Check dense MLPs and binary Q/K through stage 1 on the Linux training host
SMOKE=1 PRUNE_MODE=baseline BINARY_QK=1 bash method/run_settings.sh 6-1x4
# Independent 10-0 control and treatment
PRUNE_MODE=baseline BINARY_QK=0 bash method/run_settings.sh 10-0
PRUNE_MODE=baseline BINARY_QK=1 bash method/run_settings.sh 10-0
```

Direct Python calls require `--binary-qk` to enable this mode. Resume with
the same settings and `RESUME=1`. The binary run rejects Taylor modes, shared
prefixes and full-precision checkpoints. Check the logged widths and block
indices. In incremental comparisons, verify that only current classifier rows
change after optimizer steps, including after resume.

## Train from scratch

After extracting the ZIP, run from the extracted package root:

```bash
bash method/run_settings.sh 10-0
bash method/run_settings.sh 9-1
bash method/run_settings.sh 6-4
bash method/run_settings.sh 6-1x4
```

Run all settings sequentially:

```bash
bash method/run_settings.sh all
```

Print all commands without creating output or training:

```bash
DRY_RUN=1 bash method/run_settings.sh all
```

Compatibility entry point for `6-1x4`:

```bash
bash method/run_6_1x4.sh
```

Fresh binary runs use `method/runs/binary_qk_<setting>_seed1/`. The floating-point
control uses `method/runs/<setting>_seed1/`. Smoke runs add the prefix `smoke_`.

## Shared Taylor pruning and recovery

The binary mask selects MLP hidden channels in decoder blocks 2–7. Blocks 1
and 8 keep width 3072. Each selected block is physically compacted together
with its optimizer moments. B1, B2, B3 and B4 keep 2688, 2304, 1920 and
1536 channels respectively, removing 12.5%, 25%, 37.5% and 50%. The former
2304-wide control trained from scratch is now called `scratch2304`.

Run these commands from the package root on the Linux training host. Choose
an idle physical GPU. The launcher uses the first visible device and a per-run
`flock` lock. It cannot prevent other runs from using the same GPU.

```bash
# Short shared, B3 and B4 check with isolated smoke_ directories
CUDA_VISIBLE_DEVICES=0 BINARY_QK=0 SMOKE=1 PRUNE_MODE=pair bash method/run_settings.sh 6-1x4

# Train the prefix once and run B3 and B4 sequentially on the same GPU
CUDA_VISIBLE_DEVICES=0 BINARY_QK=0 PRUNE_MODE=pair bash method/run_settings.sh 6-1x4

# Repeat with RESUME=1 after an interruption. Keep SMOKE=1 for a smoke run.
CUDA_VISIBLE_DEVICES=0 BINARY_QK=0 RESUME=1 PRUNE_MODE=pair bash method/run_settings.sh 6-1x4
```

For separate GPUs, finish the first command below before starting either
branch. Use this workflow as an alternative to `pair` for the same setting.

```bash
CUDA_VISIBLE_DEVICES=0 BINARY_QK=0 PRUNE_MODE=shared bash method/run_settings.sh 6-4
CUDA_VISIBLE_DEVICES=0 BINARY_QK=0 FROM_SHARED=1 PRUNE_MODE=b3 bash method/run_settings.sh 6-4
CUDA_VISIBLE_DEVICES=1 BINARY_QK=0 FROM_SHARED=1 PRUNE_MODE=b4 bash method/run_settings.sh 6-4
```

- The dense 40,000-step schedule is unchanged. The shared process stops after
  update 32,000. It saves `pre_score.pth` at 30,000 and `pre_prune.pth` after
  scoring steps 30,001–32,000, before any channels are removed. Both branches
  rank the same scores and start their own optimization at step 32,001.
- `6-4` and `6-1x4` share the same six base classes in the same order. Their
  common prefix lives in `method/runs/shared_6-4_seed1/`. Other base splits
  and seeds have separate prefixes. Keep dataset contents and ordering fixed.
  Different seeds can be selected with `SEED`. Use `DRY_RUN=1` to inspect commands.
- With `BINARY_QK=0`, `PRUNE_MODE=b3` or `b4` alone trains independently from step zero.
  `FROM_SHARED=1` also supports baseline, B1 and B2 in fresh output directories.
  Existing B1 and B2 runs remain untouched. Do not mix old scratch B3 outputs
  with Taylor B3. Verify classifier row restoration before comparing older runs.
- `latest.pth` rolls every 1,000 updates and before evaluation. Set
  `SAVE_EVERY` to change the interval. Successful stage saves replace the
  need for that temporary checkpoint. Budget roughly 1 GB per dense training
  snapshot plus space for atomic replacement and completed stage checkpoints.
- `RESUME=1` resumes the newest local checkpoint by modification time, skips
  completed stages and starts missing branches. Preserve timestamps if copying
  checkpoints. Before the first save, a retry starts at the original fork or
  at step zero. Interrupted evaluation and basis collection repeat safely.
  The Python trainer accepts `--resume auto`, `--resume PATH` or
  `--from-shared PATH`. Legacy stage checkpoints lack exact RNG recovery.
- Report fork-only time separately from the shared prefix. Run
  `method/env/bin/python method/code/report_b1_efficiency.py --gpu --train`
  on an idle card for the five-model efficiency comparison.

Run regression tests from `method/code` with
`../env/bin/python -m unittest test_taylor_channels test_training_state`.

## Monitor

Example for `6-4`:

```bash
tail -f method/runs/6-4_seed1/train.log
cat method/runs/6-4_seed1/metrics.csv
ls -lh method/runs/6-4_seed1/stage_*_checkpoint.pth
nvidia-smi
```

`train.log` records losses, jitter ratio and CFNS/DSNS residuals.
`metrics.csv` is updated atomically after evaluation with per-class and macro
I-AUROC, P-AUROC, AUPRO and classification accuracy.

## Fixed training configuration

| Item | Value |
|---|---:|
| Stage-0 iterations | 40,000 |
| Incremental-stage iterations | 5,000 |
| Image / crop / metric size | 448 / 392 / 256 |
| Batch size | 16 |
| Learning rate | 0.002 |
| RGB / depth fusion | 0.5 / 0.5 |
| Feature jitter scale / probability | 20 / 1.0 |
| CFNS energy / maximum rank | 0.995 / 128 |
| DSNS energy / maximum rank | 0.97 / 32 |
| Seed | 1 |

## ZIP contents

```text
Final-Continual-RGBD-AD-with-data/
├── README.md
├── method/
│   ├── code/
│   ├── env/
│   ├── run_settings.sh
│   ├── run_6_1x4.sh
│   └── PACKAGE_AUDIT.txt
└── data/
    ├── MVTec3D-processed/
    └── EyeCandies-processed/
```

`method/checkpoints/` is excluded from the ZIP by design.
