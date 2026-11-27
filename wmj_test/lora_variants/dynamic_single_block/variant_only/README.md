# Variant-only dynamic single-block LoRA-HPSR

This experiment is the one-bottleneck counterpart of
`multi_bottleneck/variant_only` and leaves the original single-block code
unchanged.

- one fresh bottleneck from a balanced layer1/layer2/layer3 deck per refresh;
- only that block's conv1/conv2/conv3 LoRA adapters are active;
- UAP objective uses the current variant only (`base=0`, `variant=1`);
- base ResNet152 remains the pseudo-label teacher and a diagnostic/FR monitor;
- early stopping uses only one global dynamic-variant best and a cumulative,
  non-resetting patience of 5;
- K=5 LoRA updates, R=5 UAP updates, rank=4, LoRA alpha=8;
- fixed 64-image held-out probe every 10 refreshes;
- input-gradient cosine and norm-ratio diagnostics match the existing
  multi-bottleneck variant-only experiment.

Run from `wmj_test/lora_variants/dynamic_single_block`:

```bash
bash variant_only/run_seed126_K5_R5.sh
```

For a configuration-only check:

```bash
bash variant_only/run_seed126_K5_R5.sh --dry_run
```

Important log records:

- `[base diagnostic only]`: base HPSR loss, never used by the UAP optimizer;
- `[dynamic_variant objective]`: the only model objective used for UAP updates;
- `[UAP gradient diversity diagnostic only]`: base/variant input-gradient
  cosine and norm ratio on current and near semantic inputs;
- `[Train diversity]` and `[Fixed probe diversity]`: prediction diagnostics;
- `[LoRA relative updates]`: effective LoRA update norm relative to the active
  convolution weights.
