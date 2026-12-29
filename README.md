# RGB-D Dinomaly2 联合主线

`bash method/run_settings.sh 6-1x4` 默认使用 `PRUNE_MODE=mainline`。从 Stage 0 独立训练，禁止复用浮点 B4、共享前缀或旧的稠密二值化断点。已完成的阶段可用相同配置和 `RESUME=1` 继续。各设置输出到 `method/runs/mainline/binary_qk_<setting>_seed<seed>/`。

- 第 2～7 层 Q/K 采用逐输出通道尺度、截断 STE 和 FP32 主权重，V 和激活保持浮点。每次阶段评估打包一次，走 Triton sign 内核。评估结束时恢复原模块，再收集带梯度的基底和保存主权重。
- Stage 0 从 3072 开始，正式训练在第 32000 步按最近 2000 步的 Taylor 分数剪枝，将第 2～7 层 MLP 保留至 1536。首尾层保持 3072。
- 从 Stage 1 起在任务损失中加入 3000 × CFNS 和 1000000 × DSNS，关闭硬投影。每步恢复并核对所有非当前类别的分类头行，续训时先核对阶段锚点。
- 10-0 没有增量阶段，只验证剪枝和二值化。其他设置可检验增量软正则。

### 两套数据集与四组训练

从项目根目录运行 `python3 method/mainline_batch.py --launch 0 1 2 3`。四个数字依次对应 10-0、9-1、6-4、6-1x4 的物理 GPU 编号，请按空闲情况替换。启动器复查显存、使用率和计算进程，并新建 `main_10_0`、`main_9_1`、`main_6_4`、`main_6_1x4` 四个 tmux 会话。每个会话先跑 MVTec3D，等四组的指标、断点和要求的可视化全部通过检查，再在同一张空闲卡上从头训练 EyeCandies。两套数据均为 seed 1。任一组失败都会阻止下一套数据启动。

MVTec3D 使用 `data/MVTec3D-processed`，结果在 `method/runs/mainline/`。EyeCandies 使用 `data/EyeCandies-processed`，结果在 `method/runs/eyecandies/mainline/`。EyeCandies 的类别按英文名排列，前六类为 CandyCane、ChocolateCookie、ChocolatePraline、Confetto、GummyBear、HazelnutTruffle，后四类依次是 LicoriceSandwich、Lollipop、Marshmallow、PeppermintCandy。单独运行 EyeCandies 可用 `DATASET=eyecandies bash method/run_settings.sh 6-1x4`。两套数据的断点不可混用。

两套数据的 `binary_qk_6-1x4_seed1/visualizations/stage_1` 到 `stage_4` 各自保存全部已见类别的测试样本。每张拼图从左到右为 RGB、真值、异常热图和叠加图。显示色阶取该阶段该类分数的 1% 至 99.95% 分位数，跨阶段比较请读取同名的 `_score.png`，将 16 位像素值乘以 2/65535。每个阶段的 `index.csv` 记录样本来源、类别、分数和文件位置。

进度与错误记录在 `method/runs/mainline/batch_seed1/`。可用 `tmux attach -t main_6_1x4` 查看第四组。若该会话因异常退出，排除故障后从项目根目录用 `tmux new-session -d -s main_6_1x4 python3 method/mainline_batch.py --worker 6-1x4` 重新加入队列，自动恢复该组最新断点。其他组替换会话名和协议名即可。

### 快速验证

从项目根目录运行。快速测试为 Stage 0 四步、Stage 1 三步，第三步剪枝。测试在内存中检查断点内容，临时指标单独写入，不覆盖实验结果。用 `test_training_state` 单独验证真实存盘和中断续训。

```bash
# 服务器，真实 RGB-D 小样本、DINOv2 和 CUDA sign
method/env/bin/python method/code/smoke_mainline.py
method/env/bin/python method/code/smoke_mainline.py --dataset eyecandies
# 本地，合成输入、小型解码器和解包参考实现
python method/code/smoke_mainline.py --cpu
# 检查四套正式命令，不启动训练
DRY_RUN=1 bash method/run_settings.sh all
# 短训练，完整评估并保留断点，需要额外磁盘空间
SMOKE=1 bash method/run_settings.sh 6-1x4
# 已完成正式训练后导出联合模型
(cd method/code && ../env/bin/python deploy_binary_qk.py --runs ../runs/mainline --kernel sign --settings 6-1x4)
```

只有完整评估能用于报告检测指标，快速测试只验证数据流、更新和模型结构。主线外的对照配置见下文。

## B4 + SoftReg 浮点对照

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
the protected rows at each step, including after resume.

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

The continual scripts default to MVTec3D. Set `DATASET=eyecandies` to train
the same protocols on the processed EyeCandies split in a separate output tree.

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

Select `PRUNE_MODE=baseline BINARY_QK=1` for the I control. All eight decoder
MLPs stay at width 3072. Only blocks 2–7 use signed Q/K weights scaled by
the mean absolute weight of each output row. V, biases, output projections,
ELU+1, normalization and the first and last blocks keep their original math.
The optimizer and the G branch's incremental hard projector operate on the
floating-point master weights. The clipped straight-through gradient passes
through for |W| ≤ 1. This simulates binary weights with floating-point GEMM.
During evaluation, packed sign projections read one bit per Q/K weight.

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
the same settings and `RESUME=1`. The dense I control rejects Taylor modes, shared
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

Dense I runs use `method/runs/binary_qk_<setting>_seed1/`. The floating-point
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
