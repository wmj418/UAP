# HPSR-aligned dynamic LoRA variant-only

这个目录用于直接对照原始 `wmj_test/PSP_UAP_HPSR.py`。

## 文件对应

- `PSP_UAP_HPSR.py`：UAP 主循环。保留原始 HPSR 的变量名、执行顺序和
  `loss_total.backward()`；搜索 `[LoRA ADDITION]` 可以看到方法插入点。
- `lora_variant.py`：所有新增 LoRA 工作，包括复制模型、注册 LoRA、动态选择
  三个 bottleneck、使用当前 UAP 训练 K 步和每 R 步刷新。
- `main_HPSR.py`：加载原始 surrogate，替换为 LoRA variant，然后调用对齐版
  `psp_uap()`。
- `run_seed126_K5_R5.sh`：与原 variant-only 实验相同的 ResNet152 参数。

## 与原始 HPSR 的核心差别

原始：

```python
model = prepare_for_model(...)
uap = psp_uap(model, args, device, prior=args.prior)
```

对齐版：

```python
base_model = prepare_for_model(...)
lora_controller = build_lora_variant(base_model, args, device)
model = lora_controller.model
uap = psp_uap(
    model,
    args,
    device,
    prior=args.prior,
    lora_controller=lora_controller,
)
```

UAP 循环中只增加：

```python
lora_controller.refresh_for_uap_iteration(i, delta)
```

刷新完成后，原始 HPSR 中所有 `model(...)` 都自然变成当前 LoRA variant 的
forward。LoRA 参数会被冻结，因此原始 `loss_total.backward()` 只更新 UAP
`delta`。

## 为运行安全保留的工程差异

- `max_iter` 使用 `args.max_iter`，而不是写死 10000。
- checkpoint 和分析图写入本实验的 `output_dir`。
- `best_uap` 在循环前初始化，避免短测试尚未计算 fooling rate 时未定义。
- 目前只允许本实验实际使用的 `hybrid` prior。

运行：

```bash
cd /mnt/experiment_data/tanzhi/PSP_UAP/wmj_test
bash lora_variants/dynamic_single_block/multi_bottleneck/variant_only/hpsr_aligned/run_seed126_K5_R5.sh
```

只检查参数和导入：

```bash
python -m lora_variants.dynamic_single_block.multi_bottleneck.variant_only.hpsr_aligned.main_HPSR --dry_run
```
