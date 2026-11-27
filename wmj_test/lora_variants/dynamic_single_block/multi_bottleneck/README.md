# Dynamic multi-bottleneck LoRA-HPSR

This is an independent experiment under the existing single-block directory.
It does not modify the single-block implementation.

Default method:

- one fresh bottleneck from each of layer1, layer2 and layer3 per refresh;
- 9 active convolutions total (conv1/conv2/conv3 for each block);
- K=5 LoRA updates on one newly sampled batch, and R=5 UAP updates;
- rank=4, LoRA alpha=8, batch size=32, LoRA lr=5e-4;
- base/variant HPSR gradient weights 0.5/0.5;
- fixed 64-image held-out synthetic probe every 10 refreshes;
- strict deterministic launch settings and timestamped final UAP files.

Run from `wmj_test/lora_variants/dynamic_single_block`:

```bash
bash multi_bottleneck/run_seed126_K5_R5.sh
```

Run with nohup:

```bash
mkdir -p multi_bottleneck/logs
nohup bash multi_bottleneck/run_seed126_K5_R5.sh \
  > multi_bottleneck/logs/nohup_seed126_K5_R5.log 2>&1 &
```

Important log records:

- `[Train diversity]`: same batch used to fit the current variant;
- `[Fixed probe diversity]`: fixed held-out images, printed every 10 refreshes;
- `[LoRA relative updates]`: relative weight update per active bottleneck;
- `[UAP gradient diversity]`: base/variant gradient cosine and norm ratio;
- base and current-variant fooling rates used by early stopping.
