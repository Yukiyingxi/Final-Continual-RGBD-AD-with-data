# RGB-D Dinomaly2 with B4 pruning and soft regularization

## B4 + SoftReg

Use `PRUNE_MODE=b4_soft` on this branch. The existing `b4` mode still runs
the hard-projection control. Both modes keep 1536 of 3072 hidden channels
in each decoder MLP in blocks 2–7. Stage 0 uses the same Taylor scores and
task loss in both modes. Starting at Stage 1 the soft mode minimizes

```text
L_task + 3000 * L_CFNS + 1000000 * L_DSNS
```

Both penalties use cumulative displacement from the current stage's initial
weights and are normalized by the number of constrained weight elements
after pruning. Soft mode never applies the hard projection. The encoder and
classifier are excluded from the subspace penalty. After each update the
trainer restores every classifier row outside the current task and checks
the protected rows at log steps, including after resume.

### Running on the Linux host

Launch one command at a time from the project root on an idle GPU. For a
quick import test, the original B4 smoke directory must still exist.

```bash
CUDA_VISIBLE_DEVICES=0 SMOKE=1 PRUNE_MODE=b4_soft bash method/run_settings.sh 6-1x4
```

For a production run choose the required setting. The second command below
is for recovering the same run after an interruption.

```bash
CUDA_VISIBLE_DEVICES=0 PRUNE_MODE=b4_soft bash method/run_settings.sh 6-1x4
CUDA_VISIBLE_DEVICES=0 RESUME=1 PRUNE_MODE=b4_soft bash method/run_settings.sh 6-1x4
```

- The launcher reads `method/runs/b4_<setting>_seed<seed>/stage_0_checkpoint.pth`
  and the matching `metrics.csv`. Smoke runs use the `smoke_` prefix on both
  directories. Set `FROM_B4=0` for a full independent run if no matching source exists.
- Each setting uses its own B4 Stage 0. The trainer checks the setting, seed,
  training options, mask, model dimensions and basis dimensions. It saves a
  separate checkpoint and only the Stage 0 metric rows under
  `method/runs/b4_soft_<setting>_seed<seed>/`. This keeps the original files
  and excludes hard-projection incremental scores from forgetting metrics.
  For `10-0` the import completes the run. Other settings begin at Stage 1.
- Look for `regularization=soft`, `hard_projection=off` and `next_stage=1`.
  The logged `reg` is the weighted pre-update penalty. It starts at zero
  because the parameters equal their anchors. Warmup can keep it zero for
  the first two steps. `post_cfns` and `post_dsns` are unweighted post-update
  values. For smoke runs check the Stage 1 checkpoint and metrics.
- The equivalent Python flags are `--prune-mode b4 --regularization soft`,
  `--lambda-cfns 3000 --lambda-dsns 1000000` and optionally
  `--from-b4-stage0 PATH`. Normal resume requires the same regularizer and weights.
  Use the merged launcher for all settings, including `6-1x4`.

Run local checks without MVTec3D data using the project environment.

```bash
method/env/bin/python smoke_test_softreg.py
(cd method/code && ../env/bin/python -m unittest test_taylor_channels test_training_state)
```

## Original package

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

Fresh outputs go to `method/runs/<setting>_seed1/`. The launcher refuses to
append to an existing run.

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
CUDA_VISIBLE_DEVICES=0 SMOKE=1 PRUNE_MODE=pair bash method/run_settings.sh 6-1x4

# Train the prefix once and run B3 and B4 sequentially on the same GPU
CUDA_VISIBLE_DEVICES=0 PRUNE_MODE=pair bash method/run_settings.sh 6-1x4

# Repeat with RESUME=1 after an interruption. Keep SMOKE=1 for a smoke run.
CUDA_VISIBLE_DEVICES=0 RESUME=1 PRUNE_MODE=pair bash method/run_settings.sh 6-1x4
```

For separate GPUs, finish the first command below before starting either
branch. Use this workflow as an alternative to `pair` for the same setting.

```bash
CUDA_VISIBLE_DEVICES=0 PRUNE_MODE=shared bash method/run_settings.sh 6-4
CUDA_VISIBLE_DEVICES=0 FROM_SHARED=1 PRUNE_MODE=b3 bash method/run_settings.sh 6-4
CUDA_VISIBLE_DEVICES=1 FROM_SHARED=1 PRUNE_MODE=b4 bash method/run_settings.sh 6-4
```

- The dense 40,000-step schedule is unchanged. The shared process stops after
  update 32,000. It saves `pre_score.pth` at 30,000 and `pre_prune.pth` after
  scoring steps 30,001–32,000, before any channels are removed. Both branches
  rank the same scores and start their own optimization at step 32,001.
- `6-4` and `6-1x4` share the same six base classes in the same order. Their
  common prefix lives in `method/runs/shared_6-4_seed1/`. Other base splits
  and seeds have separate prefixes. Keep dataset contents and ordering fixed.
  Different seeds can be selected with `SEED`. Use `DRY_RUN=1` to inspect commands.
- `PRUNE_MODE=b3` or `b4` alone trains independently from step zero.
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
