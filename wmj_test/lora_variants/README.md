# ResNet-152 ConvLoRA 变体

这组代码从同一个 ImageNet 预训练 ResNet-152 分别训练两个独立的 LoRA
adapter。LoRA 训练只使用交叉熵（CE），不使用知识蒸馏：

- `layer12`：给 `layer1` 和 `layer2` 的 33 个 bottleneck 卷积加 LoRA；
- `layer3_early`：给 `layer3.0` 至 `layer3.20` 的 63 个 bottleneck 卷积加 LoRA；
- 两个 adapter 都使用 `rank=4`、`lora_alpha=8`，但从同一个干净的
  ResNet-152 独立开始训练；
- 原始 ResNet-152 权重和 BatchNorm 全部冻结，只更新 LoRA 的 A/B 矩阵。

`lora_alpha=8` 是 LoRA 更新的缩放系数。实际加入卷积权重的更新是
`(lora_alpha / rank) * B @ A`，因此当前缩放倍数为 `8 / 4 = 2`。它与 HPSR
命令中的 `--alpha 1` 不是同一个参数；后者仍是邻域 sharpness 正则的系数。

## 文件结构

- `conv_lora.py`：卷积权重的低秩参数化，目标模块仍是 `nn.Conv2d`；
- `targets.py`：两个变体的精确目标层；
- `synthetic_dataset.py`：按数字读取 `0` 至 `999` 类别，并逐类划分数据；
- `adapter_io.py`：只保存和加载 LoRA 参数；
- `train_resnet152_lora.py`：CE-only 训练；
- `validate_resnet152_lora.py`：检查精度、模型差异和加载正确性；
- `train_resnet152_lora.sh`：依次训练两个变体。

HPSR 的新增入口在上一级目录：

- `../PSP_UAP_HPSR_LoRA.py`：三模型 HPSR 核心；
- `../main_HPSR_LoRA.py`：加载 Base、LoRA-1、LoRA-2；
- `../PSP_HPSR_LoRA_ALL.sh`：按原实验的 15 个种子运行。

原来的 `main_HPSR.py`、`PSP_UAP_HPSR.py` 和 `PSP_HPSR_ALL.sh` 没有修改。

## 训练

建议使用原项目环境：

```bash
cd /mnt/experiment_data/tanzhi/PSP_UAP
PYTHON_BIN=/home/ubuntu/anaconda3/envs/PSP_env/bin/python \
  bash wmj_test/lora_variants/train_resnet152_lora.sh
```

默认数据目录是：

```text
wmj/artifitial_imgs1/focus_logit(max)/resnet152
```

程序不会使用 `ImageFolder` 的字符串类别顺序，而是把目录名直接转成整数标签，
避免 `10` 被错误映射为类别 2。当前数据会在每一类内部固定划分为 8 张训练图和
2 张验证图。两个变体使用不同的训练 seed 和 bootstrap 样本。

默认输出：

```text
checkpoints/resnet152_layer12_r4_a8_seed0.pt
checkpoints/resnet152_layer3_early_r4_a8_seed1.pt
```

训练信息会实时显示在终端，并同时保存到：

```text
logs/resnet152_layer12_r4_a8_seed0.log
logs/resnet152_layer3_early_r4_a8_seed1.log
```

每个 epoch 会记录 train/validation 的 loss 和 accuracy。训练过程中可以在另一个
终端使用 `tail -f` 持续查看对应日志。

## 验证

分别执行：

```bash
PYTHON=/home/ubuntu/anaconda3/envs/PSP_env/bin/python

$PYTHON wmj_test/lora_variants/validate_resnet152_lora.py \
  --checkpoint wmj_test/lora_variants/checkpoints/resnet152_layer12_r4_a8_seed0.pt

$PYTHON wmj_test/lora_variants/validate_resnet152_lora.py \
  --checkpoint wmj_test/lora_variants/checkpoints/resnet152_layer3_early_r4_a8_seed1.pt
```

验证集没有预先规定必须达到的绝对准确率。它的主要用途是从 5 个 epoch 中选择
验证准确率最高的 checkpoint，并发现过拟合或模型崩坏。建议同时检查：

- `base_conv_count` 与 `variant_conv_count` 必须都是 155；
- `disabled_lora_max_absolute_difference` 必须不超过 `1e-4`；
- `mean_absolute_logit_difference` 应大于 0，证明 adapter 确实改变了模型；
- LoRA 验证准确率不应相对 Base 大幅下降。可先把下降不超过 5 个百分点作为排查线，
  但这不是论文方法的硬性阈值；
- 最终是否是有用的变体，应结合模型间预测/梯度差异以及 UAP 的迁移 fooling rate 判断。

## 运行三模型 HPSR

完成两个 adapter 的训练和验证后运行：

```bash
cd /mnt/experiment_data/tanzhi/PSP_UAP/wmj_test
PYTHON_BIN=/home/ubuntu/anaconda3/envs/PSP_env/bin/python \
  bash PSP_HPSR_LoRA_ALL.sh
```

终端输出会同时按随机种子保存到：

```text
wmj_test/results/lora_hpsr/logs/resnet152_lora_hpsr_seed=0.log
wmj_test/results/lora_hpsr/logs/resnet152_lora_hpsr_seed=1.log
...
```

每个日志包含各轮三个模型的 prior 权重、当前/邻域 loss、集成 loss、阶段性 fooling
rate 和 checkpoint 信息。HPSR 每轮输出较多，因此完整 15-seed 实验的日志文件会比较大。

### 结构化诊断

默认还会为每个 seed 生成：

```text
wmj_test/results/lora_hpsr/diagnostics/resnet152_lora_hpsr_seed=<seed>.jsonl
```

诊断分为三档：

- 启动时一次：两个 adapter 的 `||DeltaW||/||W||`，以及固定 64 张图片上的准确率、
  预测一致率、logits L1/cosine/KL、`layer1.2`、`layer2.7`、`layer3.20`、
  `layer4.2` 的特征余弦相似度；
- 每 20 轮：三模型各自对完整 HPSR 目标
  `L + alpha * |L - L_near|` 的 UAP 梯度范数、两两余弦、与集成梯度的对齐程度、梯度抵消比例、
  prior 权重熵及最大权重计数、sharpness gap、`loss < near` 比例、UAP 范数、饱和率、
  相邻轮梯度余弦和 Adam 更新量；
- 原阶段性 FR 检查时：分别记录 Base、LoRA-layer12、LoRA-layer3 的 fooling rate，
  但早停仍只采用 Base FR，保证原有早停标准不变。
- UAP 完成后：把默认五个目标模型的最终迁移 fooling rate 追加到同一个 JSONL，便于
  将训练期梯度多样性与最终黑盒迁移结果对应分析。

这些额外模型 FR 会增加阶段性评估时间。如果只想复现实验而关闭全部新增诊断，可在
`main_HPSR_LoRA.py` 命令中加入 `--disable_diagnostics`。

训练结束后可以把 JSONL 自动展开成 CSV 并生成曲线：

```bash
cd /mnt/experiment_data/tanzhi/PSP_UAP

/home/ubuntu/anaconda3/envs/PSP_env/bin/python \
  wmj_test/analyze_lora_hpsr_diagnostics.py \
  wmj_test/results/lora_hpsr/diagnostics/resnet152_lora_hpsr_seed=126.jsonl
```

默认生成：

```text
resnet152_lora_hpsr_seed=126_analysis/
├── iterations.csv
├── fooling_rates.csv
├── run_summary.json
├── gradient_pairwise_cosine.png
├── gradient_ensemble_health.png
├── sharpness_and_uap.png
├── prior_weights.png
└── interim_model_fooling_rates.png
```

每轮只生成一份 Gauss、Jigsaw 和 Perlin 输入，三个模型共享完全相同的输入。随后每个
模型独立计算自己的三种 prior 权重和完整 HPSR 激活损失，最后对三个模型的损失等权
平均，并只更新一个共享的 UAP `delta`。除“单模型变成三模型”之外，HPSR 的 prior、
前 65% 卷积层、邻域正则和输入变换均保持原设置。

## 在线单 LoRA + HPSR（seed 126）

在线版本不加载上述离线 checkpoint。它始终只保留一个 `layer3_early` adapter：每
10 次 UAP 更新后丢弃旧参数，以独立但持续的 seed-126 LoRA 随机流重新初始化，并用
当前 UAP 和一批 ResNet-152 合成图片训练 3 步。LoRA 的硬伪标签来自冻结 Base 对干净
合成图的预测，损失为：

```text
0.5 * CE(LoRA(x), BaseLabel(x))
+ 0.5 * CE(LoRA(x + stopgrad(UAP)), BaseLabel(x))
```

随后冻结 adapter，用 Base 和当前 LoRA 变体各 0.5 的权重更新共享 UAP。早停和最终
五模型测试沿用原 HPSR，其中早停只查看 Base ResNet-152。

一键完成训练和五模型测试：

```bash
cd /mnt/experiment_data/tanzhi/PSP_UAP/wmj_test
bash lora_variants/run_online_hpsr_seed126.sh
```

手动修改刷新周期，例如改为每 5 次 UAP 更新刷新：

```bash
LORA_REFRESH_INTERVAL=5 \
  bash lora_variants/run_online_hpsr_seed126.sh
```

也可以在命令末尾覆盖任意参数。例如先运行 20 次做环境检查且不保存中间 UAP：

```bash
MAX_ITER=20 CHECKPOINT_INTERVAL=0 \
  bash lora_variants/run_online_hpsr_seed126.sh --lora_batch_size 8
```

在线版本文件为：

- `online_hpsr.py`：LoRA 刷新、独立随机流和双模型 HPSR；
- `main_online_hpsr.py`：训练、保存与五模型测试入口；
- `run_online_hpsr_seed126.sh`：seed 126 一键脚本。
