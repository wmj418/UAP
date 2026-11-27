# Static AE-UAP auxiliary + original HPSR

This experiment replaces the pretrained ResNet152 surrogate in the original
HPSR entry point with the exported static AE-UAP layer-39 auxiliary model.
The original `PSP_UAP_HPSR.py`, `loss.py`, priors, optimizer, early stopping,
and five-model evaluation are reused directly.

The exported model's ImageNet normalizer remains enabled.  Therefore HPSR
priors and UAP inputs are normalized inside the static surrogate.  During
early stopping, a local evaluator sends raw `[0,1]` ImageNet tensors to this
surrogate to avoid double normalization.  Final evaluation on ordinary
torchvision target models still uses the original external normalization.
The original HPSR source files and the checkpoint on disk are not modified.

Full ResNet152 has 155 convolution layers under HPSR's layer collector, so
`p_rate=0.65` selects 100.  The static model has 124; its runtime rate is mapped
to `100/124` so both experiments optimize the first 100 convolution layers.

Run:

```bash
cd /mnt/experiment_data/tanzhi/PSP_UAP/wmj_test
bash lora_variants/dynamic_single_block/multi_bottleneck/static_ae_hpsr/run_seed126.sh
```

Results and logs are written under this directory's `results/` and `logs/`.

After UAP training, the run also prints diagnostics against the ordinary
pretrained ResNet152 using the same field definitions as the dynamic
variant-only experiment:

- `[Fixed probe diversity]` on 64 held-out synthetic images;
- `[Static diagnostic fooling rates]` on the fixed 1000-image ImageNet split;
- `[UAP gradient diversity diagnostic only]` on shared hybrid priors at the
  final UAP (`current_cosine`, `current_norm_ratio`, `near_cosine`, and
  `near_norm_ratio`).

These diagnostics do not participate in UAP optimization or early stopping.
