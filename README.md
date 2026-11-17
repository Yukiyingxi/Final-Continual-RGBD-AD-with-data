# RGB-D Dinomaly2 Continual Anomaly Detection with Soft Regularization

## Method

- Input: aligned RGB and XYZ. The dataloader renders XYZ online as a replicated
  three-channel depth image.
- Frozen DINOv2 ViT-B/14 RGB/depth encoder.
- Fixed feature fusion: `0.5 RGB + 0.5 depth` at every fused encoder group.
- One shared Dinomaly2 bottleneck/decoder and one fixed ten-output classifier.
- Feature jitter and category-decoupling classification loss during training.
- Replay-free CFNS and DSNS soft regularization during incremental stages. The
  penalty measures parameter updates from the start of each stage.
- Only compact aggregate null-space bases are stored; no old sample or
  per-example feature is retained.

## Data

The continual scripts use processed MVTec3D. The default path is
`data/MVTec3D-processed/` relative to the repository root. The dataset, Python
environment and model checkpoints are stored outside Git. Set `DATA_DIR` to the
absolute path of the processed dataset on your server.

## Category order and settings

Fixed category order:

```text
bagel, cable_gland, carrot, cookie, dowel, foam,
peach, potato, rope, tire
```

All settings use the same model, optimizer and fusion ratio. The soft penalty
applies after stage 0, so `10-0` runs without it.

| Setting | Stage 0 | Incremental stage(s) |
|---|---|---|
| `10-0` | all ten categories | none |
| `9-1` | first nine categories | `tire` |
| `6-4` | first six categories | remaining four together |
| `6-1x4` | first six categories | `peach`, `potato`, `rope`, `tire` one by one |

## Original hard-projection baseline

The original `6-1x4` checkpoint produced these stage-4 ten-category macro
means.

| I-AUROC | P-AUROC | AUPRO | Classification accuracy |
|---:|---:|---:|---:|
| 78.56 | 98.17 | 94.00 | 36.35 |

## Train from scratch

Run from the repository root. The launcher defaults to
`method/env/bin/python`. Set `PYTHON` to the absolute path of the Python
executable in your server environment. The DINOv2 weights are cached in
`method/code/backbones/weights/`.

```bash
bash method/run_settings.sh 10-0
bash method/run_settings.sh 9-1
bash method/run_settings.sh 6-4
bash method/run_settings.sh 6-1x4
```

To use your existing server environment and dataset, pass absolute paths. The
same command also runs all settings sequentially.

```bash
PYTHON=/path/to/env/bin/python DATA_DIR=/path/to/MVTec3D-processed bash method/run_settings.sh all
```

Print all commands without creating output or training:

```bash
DRY_RUN=1 bash method/run_settings.sh all
```

Compatibility entry point for `6-1x4`:

```bash
bash method/run_6_1x4.sh
```

Fresh outputs go to `method/runs/model2_soft_mvtec_<setting>_seed1/`. The launcher refuses to
append to an existing run.

## Monitor

Example for `6-4`:

```bash
tail -f method/runs/model2_soft_mvtec_6-4_seed1/train.log
cat method/runs/model2_soft_mvtec_6-4_seed1/metrics.csv
ls -lh method/runs/model2_soft_mvtec_6-4_seed1/stage_*_checkpoint.pth
nvidia-smi
```

`train.log` records losses, jitter ratio and the relative norms of the
CFNS and DSNS components of the stage update.
`metrics.csv` is appended after each completed stage with per-class and macro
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
| CFNS / DSNS soft penalty coefficients | 3000 / 1000000 |
| Seed | 1 |

## Smoke test without data

Run `python smoke_test_softreg.py` with the training dependencies installed.
It checks the soft penalty and its gradients, the training CLI, CPU model
construction with a placeholder encoder, and two synthetic incremental
optimization steps. For the loss and gradient checks with only PyTorch,
run `python smoke_test_softreg.py --core-only`.
