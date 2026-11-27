# 与原始 PSP_UAP_HPSR.py 的逐段对应

比较对象：

- 原始：`/mnt/experiment_data/tanzhi/PSP_UAP/wmj_test/PSP_UAP_HPSR.py`
- 对齐版：本目录的 `PSP_UAP_HPSR.py`

| 功能 | 原始代码 | 对齐版代码 | 性质 |
|---|---:|---:|---|
| `psp_uap` 入口 | 129 | 51 | 相同职责；增加 `lora_controller` 参数 |
| UAP/Adam 初始化 | 131–158 | 71–103 | HPSR 原逻辑 |
| 验证集与三套 prior args | 159–165 | 104–113 | HPSR 原逻辑 |
| UAP 主循环 | 166 | 121 | HPSR 原逻辑 |
| LoRA 刷新 | 无 | 127–131 | 方法新增，唯一主循环插入点 |
| curriculum 与三种 prior | 191–215 | 153–190 | HPSR 原逻辑 |
| `delta_near` | 240–245 | 237–241 | HPSR 原逻辑 |
| Gauss 输入/KD | 246–269 | 242–288 | HPSR 原逻辑 |
| Jigsaw 输入/KD | 273–294 | 289–335 | HPSR 原逻辑 |
| Perlin 输入/KD | 296–316 | 336–382 | HPSR 原逻辑 |
| 动态 prior 权重 | 317–325 | 383–392 | HPSR 原逻辑 |
| 激活损失 | 326–350 | 393–471 | HPSR 原逻辑 |
| HPSR 邻域总损失 | 351–355 | 473–478 | 数学与调用相同 |
| `loss_total.backward()` | 357 | 481 | 完全保留；forward 模型换成 LoRA variant |
| Adam 与 epsilon clamp | 358–372 | 482–499 | HPSR 原逻辑 |
| 饱和检测 | 373–380 | 500–505 | HPSR 原逻辑 |
| fooling rate/早停 | 387–407 | 515–545 | 原逻辑；`model` 现在是当前 variant |
| 饱和缩放 | 409–416 | 546–553 | HPSR 原逻辑 |
| 梯度相似度图 | 417–431 | 555–568 | HPSR 原逻辑，输出路径本地化 |

行号在后续编辑后可能少量移动，稳定定位方式如下：

```bash
rg -n "LoRA ADDITION|ENGINEERING DIFFERENCE|loss_total.backward|for i in tqdm" PSP_UAP_HPSR.py
```

## 真正的方法改动

主循环只有一个新增调用：

```python
lora_controller.refresh_for_uap_iteration(i, delta)
```

另外，调用 `psp_uap()` 时传入的 `model` 从原始 surrogate 换成了 LoRA
variant。LoRA 训练细节全部在 `lora_variant.py` 及其调用的上层
`multi_bottleneck/trainer.py` 中。

## 明确保留的工程差异

源码以 `[ENGINEERING DIFFERENCE]` 标出：

1. `max_iter` 可配置，而不是固定 10000。
2. 短测试开始时初始化 `best_uap`，避免未做 fooling-rate 检查就返回时报错。
3. checkpoint 和分析图写入本实验 `output_dir`，不覆盖原始结果。
