# Variant-only dynamic multi-bottleneck LoRA-HPSR

This is an independent ablation. It does not modify the existing 0.5/0.5
multi-bottleneck implementation.

- UAP objective: base weight 0, current dynamic variant weight 1.
- Early stopping: only the dynamic variant cumulative no-improvement count.
- Patience remains 5 and is cumulative/non-resetting, matching the selected
  legacy HPSR semantics.
- The base ResNet152 still creates clean pseudo-labels and is logged for
  monitoring, but its loss and fooling-rate counter never control UAP updates
  or stopping.
- Each refresh activates one bottleneck in each of layer1/layer2/layer3.
- K=5 LoRA updates, R=5 UAP updates, rank=4, LoRA alpha=8.
- Final saving still uses the stopping-time UAP; every iteration is also saved.

Run from `wmj_test/lora_variants/dynamic_single_block`:

```bash
bash multi_bottleneck/variant_only/run_seed126_K5_R5.sh
```

Nohup:

```bash
mkdir -p multi_bottleneck/variant_only/logs
nohup bash multi_bottleneck/variant_only/run_seed126_K5_R5.sh \
  > multi_bottleneck/variant_only/run.log 2>&1 &
```

