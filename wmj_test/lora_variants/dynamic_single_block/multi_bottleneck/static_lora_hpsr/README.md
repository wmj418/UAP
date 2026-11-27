# Static LoRA ResNet152 + original HPSR

This experiment is intentionally separate from the online/dynamic LoRA code.

1. Freeze an ImageNet-pretrained ResNet152 teacher and backbone.
2. Register rank-4, alpha-8 ConvLoRA on `conv1/2/3` in `layer1[0:3]`,
   `layer2[0:8]`, and `layer3[0:21]` (96 convolution targets).
3. Train only LoRA A/B on the same class-balanced 8000-image synthetic train
   split used by dynamic LoRA. Labels are clean teacher argmax pseudo-labels.
4. Use only clean CE; no UAP or adversarial image enters offline LoRA training.
5. Select the adapter by held-out teacher agreement (validation CE breaks ties),
   fold `(alpha/r)BA` into the ordinary convolution weights, verify logits, and
   save a standard ResNet152 state dict with metadata.
6. Load that one static model as the sole HPSR surrogate. The original HPSR
   objective, priors, `p_rate=0.65`, early stopping, and five-model evaluation
   remain unchanged.

The model has no internal normalizer. Synthetic images are ImageNet-normalized
outside the model during LoRA training. HPSR training and evaluation retain the
same input handling as the existing dynamic LoRA/original HPSR pipeline.

After UAP training, the run prints these base-vs-static diagnostics:

- `[Fixed probe diversity]` on 64 held-out synthetic images;
- `[Static diagnostic fooling rates]` on the fixed 1000-image ImageNet split.

They are diagnostic only and do not change the UAP loss or early stopping.

During UAP training, every fooling-rate check also prints aligned full-objective
Base-vs-Static-LoRA gradient diagnostics.  The temporary neighboring point is
the original HPSR definition `delta - neighbor_step * sign(latest gradient)`
without clamping.  Both `gradient_same_variant_weights` and
`gradient_each_own_weights` are computed with respect to the post-update,
clamped UAP.  The diagnostic preserves all RNG streams and does not modify the
optimizer update, loss, early stopping, or checkpoints.

For a diagnostics-only run from an already saved `--uap_path`, the latest
training gradient is unavailable.  That mode retains the clearly labelled
legacy post-hoc input-gradient diagnostic instead of claiming to reconstruct
the aligned neighboring point.

## Commands

Train and export only:

```bash
bash train_static_lora.sh
```

Run HPSR from the latest exported model:

```bash
bash run_static_lora_hpsr.sh
```

Train LoRA, export, train UAP, and evaluate in one command:

```bash
bash run_all.sh
```

Override the number of offline LoRA epochs with `LORA_EPOCHS`, for example:

```bash
LORA_EPOCHS=10 bash run_all.sh
```
