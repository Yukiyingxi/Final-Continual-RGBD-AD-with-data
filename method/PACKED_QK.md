# I 分支的 QK 训练与推理

## 联合主线

默认启动器使用 mainline。正式模型用 `--runs ../runs/mainline --kernel sign` 导出。
第 2～7 层 MLP 的宽度从断点读入，B4 为 1536，原 I 分支为 3072。
训练断点保留 FP32 主权重，阶段评估使用打包 Q/K。下方训练内核对照仅适用于显式选择的稠密 I 分支。

## 训练与效率对照

从仓库同步 `method/run_settings.sh` 和 `method/code` 的变更，包含新增文件。
默认 `W1_TRAIN_KERNEL=qat` 保留原训练方式。`dot` 与 `sign` 在解码器第 2 至 7 层
每次前向重新打包 Q/K 符号，复用推理内核，并在反向读取相同的位计算输入梯度。
`dot` 按块还原浮点数做点积，`sign` 用符号选择做加减。两者都保留 FP32 缩放、
激活、主权重、V、权重梯度和优化器，沿用截断 STE。MLP 保持 3072。
训练 checkpoint 仍保存主权重，固定打包权重请用下方部署命令导出。

在服务器上依次检查 CUDA、打包、前向、梯度和更新。测试中两种内核都需要通过。

```bash
cd /data/xyx/Final-Continual-RGBD-AD-with-data/method
export CUDA_VISIBLE_DEVICES=0 PRUNE_MODE=baseline BINARY_QK=1
./env/bin/python -c 'import torch,triton; assert torch.cuda.is_available(); print(torch.__version__,triton.__version__,torch.cuda.get_device_name())'
./env/bin/python -u code/test_w1_train.py
PRUNE_MODE=baseline W1_TRAIN_KERNEL=dot SMOKE=1 bash run_settings.sh 6-1x4
./env/bin/python -u code/report_b1_efficiency.py --w1-train-kernels dot sign --train --train-batch 16 --warmup 10 --steps 50 --rounds 4
```

测速在同一 GPU 上轮换 FP32、原 QAT、dot、sign，固定初始种子及同一批缓存的真实样本。
测量 10-0 阶段 0 的前向、损失、反向、梯度裁剪、优化器和调度器，包含每步打包，
排除数据加载、首次编译、测试集评估、存盘及增量阶段的投影。使用临时模型，不写训练断点。
查看 `runs/efficiency_*/efficiency.csv` 的 `train_ms_step`、`train_pairs_s` 和
`train_peak_GB`。节省率为正代表节约，为负代表额外开销，`_vs_qat` 以原 QAT 为对照，
其余节省率以 FP32 为对照。`rounds.csv` 保存每轮实测值。稠密等效 FLOPs 和打包载荷估算
不能用来推算训练加速或显存节省。

按实测选择内核，以下以 dot 为例。仅测速无需跑完四组，确认训练对检测指标的影响需要重训。

```bash
PRUNE_MODE=baseline W1_TRAIN_KERNEL=dot bash run_settings.sh all
./env/bin/python code/report_b1_efficiency.py --w1-train-kernels dot
```

新结果保存在 `runs/w1train_dot/` 或 `runs/w1train_sign/`。中断后对同一内核和设置加
`RESUME=1`，禁止跨内核续训。每步恢复并检查所有非当前类别的分类头行，续训时先验证阶段初值。
`training.csv` 按 seed 1 的四种设置列出最终 Mean 和相对 QAT 的百分点差值。
标记为 `legacy_unverified` 的历史结果请单列，使用前核对分类头恢复逻辑。
若要部署新训练的模型，给下方部署命令增加 `--runs ../runs/w1train_dot` 或对应的 sign 目录。

## QK 推理部署

在 Linux 训练机的 `method/code` 目录运行。沿用原 I 分支的训练环境和测试集。
只需同步 `packed_qk.py`、`packed_qk_triton.py`、`deploy_binary_qk.py`、`test_packed_qk.py`。
原有 QAT 断点可以直接部署。每次执行创建新目录，四个最终模型约需 2.24 GB 磁盘。

```bash
cd /data/xyx/Final-Continual-RGBD-AD-with-data/method/code
export CUDA_VISIBLE_DEVICES=0
../env/bin/python -c 'import torch,triton; assert torch.cuda.is_available(); print(torch.__version__,triton.__version__,torch.cuda.get_device_name())'
../env/bin/python -m unittest -v test_packed_qk
../env/bin/python -u deploy_binary_qk.py --settings 10-0 --smoke
../env/bin/python -u deploy_binary_qk.py --batch 1 16 --rounds 4 --warmup 10 --steps 50
```

默认读取 `../runs/binary_qk_<setting>_seed1/stage_<stage>_checkpoint.pth`。
10-0、9-1、6-4、6-1x4 分别读取 0、1、1、4。用 `--seed`、`--runs`、`--data` 可覆盖默认值。
如需逐阶段指标，加 `--all-stages`。比较遗忘时可指定 `--kernel sign` 或 `--kernel dot` 使各阶段使用同一实现。
有同版本独立全精度对照时，可加 `--baseline-runs ../runs`，对应目录为
`<setting>_seed1`。此选项只增加效率对照，不用于数值等价性验证。
不要将未核实分类头恢复逻辑的旧实验与当前实验合并报告。复核增量训练和断点续训时，
检查每次优化后所有非当前类别的分类头权重与阶段起点一致。

## 存储和算子

第 2～7 层的每个 Q/K 输出通道使用一个 FP32 平均绝对值。一个 uint8 保存 8 个符号，
最低位对应第一个输入，非负为 1。Q/K 符号和尺度共 921600 字节。V、偏置和其他权重保持浮点。
导出只含模型、结构配置和阶段标签，不含优化器、子空间基底或原始 Q/K 权重。
部署文件用于推理，续训仍使用原断点。

- `qat` 在每次前向重新量化，使用原 I 分支的投影。
- `frozen_fp32` 预先展开同一组有效权重，以普通 FP32 线性层运行，隔离重复量化开销。
- `sign` 在 Triton 内按符号加减 FP32 输入，归约后一次缩放并加偏置。
- `dot` 在 Triton 内按块解码符号，使用 FP32 点积，关闭 TF32。此路径仍然使用乘加。
- 两种 GPU 内核均直接读取压缩权重，V 使用独立的浮点矩阵乘法。没有 CUDA 时不会自动切换到浮点测速。
- `reference` 是显式解包的离线校验实现，不参与性能比较。

## 结果与判定

输出路径见首行 Output。正式结果位于 `../runs/w1a32_<时间>/`，冒烟测试目录前缀为 `smoke_w1a32_`。
`environment.json` 记录运行环境和选项。根目录 `comparison.csv` 汇总通过检查的配置。
只用正式结果报告性能。单个配置失败时看 `failures.json` 和终端中的异常，并保留失败记录。

1. `storage.json` 区分权重及缓冲区字节数与实际文件大小。重载后检查每个二值权重完全一致。
2. `equivalence.json` 先记录解包后用原 FP32 线性层运行的 `reference`，再分别记录所选内核。
   任一路径出现数值超限时继续记录其他路径，最终有失败则停止测速。每类抽取可用的正常和缺陷样本各一个。
   默认 `--decoder-check elementwise`，atol、rtol 均为 1e-4。两个解码特征组分别记录
   `raw_max_abs`、`raw_failed`、`raw_elements` 和超出容差最多的数值对 `raw_worst`。
   最大绝对差与超出容差最多的元素可能不同。
   可选 `--decoder-check token` 只对打包内核的解码特征采用逐空间位置的向量判据
   `||new-ref||₂ <= atol + rtol * ||ref||₂`。该模式仍报告逐元素结果，若
   `decoder_elementwise_passed=false` 必须注明逐元素检查失败。两种模式都要求投影、每组原始余弦异常图、
   logits、最终热图和图像分数通过逐元素检查，预测类别一致，reference 保持逐元素检查。
3. `efficiency.csv` 与 `rounds.csv` 记录交替测速。full 为完整模型前向，使用预加载的 RGB-D 输入，
   不含 I/O 和热图后处理。block2_qkv 单测第 2 层融合投影，使用同形随机输入。
   峰值是 PyTorch 的 CUDA 最大已分配显存。time_drop_pct 为正表示省时，为负表示变慢。
   speedup 大于 1 才表示相对该对照有加速。显存和时间均不能替代能耗测量。
4. 默认从 sign、dot 中选第一个 batch 下 full 平均耗时更短者，即使二者都比浮点慢也会明确列出结果。
   正式模式用原训练评估函数对 QAT 和选中内核分别跑完整测试集。结果在 `qat/metrics.csv`、
   `packed/metrics.csv` 与 `metric_delta.csv`。每个类别及均值的六项指标最大绝对差默认不得超过 1e-4。
   `--smoke` 不执行全量指标复评。只有正式模式通过后才会打印 FULL CHECKS PASSED。

## 单独加载

在 method/code 中，令 folder 指向通过检查的一个配置目录。输入为原预处理的六通道 FP32 张量。

```python
import json
import torch
from pathlib import Path
from deploy_binary_qk import load_deployment

folder = Path(folder)
report = json.loads((folder / "summary.json").read_text())
model = load_deployment(folder / "packed.pth", kernel=report["kernel"], device="cuda")
with torch.inference_mode():
    output = model(image.cuda(), disable_jitter=True)
```
