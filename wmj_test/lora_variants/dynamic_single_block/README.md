# Dynamic single-block LoRA-HPSR (K=5, R=5)

This directory is an independent experiment. It does not modify the original
HPSR implementation or the existing fixed-layer Online-LoRA implementation.

- Source model: ResNet-152; seed: 126.
- HPSR arguments match `PSP_HPSR_ALL.sh`.
- Every refresh selects one bottleneck from layer1 (0-2), layer2 (0-7), or
  layer3 (0-20), with balanced stage decks.
- Only conv1/conv2/conv3 of that block are enabled.
- A/B and AdamW are recreated for the selected block; K=5 updates use one new
  synthetic batch and the clean/adversarial CE objective.
- The resulting variant is held for R=5 UAP updates.
- Base and variant HPSR gradients have weights 0.5/0.5.
- Early stopping keeps HPSR's cumulative semantics and stops only when both
  base and variant counters reach 5. Variant best values are stage-specific.
- The final (stopping-time) UAP is saved and then evaluated on the original
  five CNN target models.

Run training and evaluation:

```bash
bash lora_variants/dynamic_single_block/run_seed126_K5_R5.sh
```

Run with nohup:

```bash
mkdir -p lora_variants/dynamic_single_block/logs
nohup bash lora_variants/dynamic_single_block/run_seed126_K5_R5.sh \
  > lora_variants/dynamic_single_block/logs/nohup_seed126_K5_R5.log 2>&1 &
```

`LORA_INNER_STEPS` and `LORA_REFRESH_INTERVAL` remain manually adjustable.

The script explicitly uses `TORCH_HOME=/home/ubuntu/.cache/torch`, so it reuses
the already verified ResNet-152 checkpoint instead of downloading it into the
temporary XDG cache.
