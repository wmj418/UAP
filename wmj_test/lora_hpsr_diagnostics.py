"""Structured diagnostics for the ResNet-152 LoRA-HPSR experiment."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from lora_variants.conv_lora import get_named_lora_modules


class JsonlLogger:
    """Write one immediately flushed JSON object per diagnostic event."""

    def __init__(self, path, mode="w"):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if mode not in {"w", "a"}:
            raise ValueError("JsonlLogger mode must be 'w' or 'a'")
        self._handle = self.path.open(mode, encoding="utf-8")

    def write(self, event, **values):
        record = {"event": event, **values}
        # Preserve NaN/Infinity if numerical instability occurs; diagnostics
        # must reveal the failure rather than terminate a long UAP run.
        self._handle.write(json.dumps(record, ensure_ascii=False, allow_nan=True) + "\n")
        self._handle.flush()

    def close(self):
        if not self._handle.closed:
            self._handle.close()


def normalized_weight_entropy(weights):
    """Return entropy in [0, 1] for one three-prior weight dictionary."""

    values = [max(float(weights[name]), 1e-12) for name in ("gauss", "jigsaw", "perlin")]
    return float(-sum(value * math.log(value) for value in values) / math.log(len(values)))


def summarize_lora_updates(model, target_names):
    """Summarize ||Delta W||_F / ||W||_F without changing model weights."""

    named_lora = get_named_lora_modules(model, target_names)
    layer_records = []
    by_stage = {}
    with torch.no_grad():
        for name in target_names:
            conv = model.get_submodule(name)
            lora = named_lora[name]
            base_weight = conv.parametrizations.weight.original
            delta_weight = (lora.scaling * (lora.lora_B @ lora.lora_A)).view_as(base_weight)
            base_norm = float(base_weight.float().norm().item())
            update_norm = float(delta_weight.float().norm().item())
            ratio = update_norm / (base_norm + 1e-12)
            stage = name.split(".", 1)[0]
            record = {
                "module": name,
                "stage": stage,
                "base_norm": base_norm,
                "update_norm": update_norm,
                "relative_update": ratio,
            }
            layer_records.append(record)
            by_stage.setdefault(stage, []).append(ratio)

    ratios = [record["relative_update"] for record in layer_records]
    stage_summary = {
        stage: {
            "count": len(values),
            "mean": float(sum(values) / len(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }
        for stage, values in by_stage.items()
    }
    top_updates = sorted(layer_records, key=lambda item: item["relative_update"], reverse=True)[:5]
    return {
        "target_count": len(layer_records),
        "relative_update": {
            "mean": float(sum(ratios) / len(ratios)),
            "min": float(min(ratios)),
            "max": float(max(ratios)),
        },
        "by_stage": stage_summary,
        "top_five_layers": top_updates,
    }


def _forward_with_pooled_features(model, images, selected_layers):
    features = {}
    handles = []

    def make_hook(layer_name):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if tensor.ndim == 4:
                tensor = tensor.mean(dim=(2, 3))
            else:
                tensor = tensor.flatten(start_dim=1)
            features[layer_name] = tensor.detach().cpu()

        return hook

    for layer_name in selected_layers:
        handles.append(model.get_submodule(layer_name).register_forward_hook(make_hook(layer_name)))
    try:
        logits = model(images)
    finally:
        for handle in handles:
            handle.remove()
    return logits.detach().cpu(), features


@torch.no_grad()
def collect_model_behavior(
    models,
    model_names,
    loader,
    device,
    max_samples=64,
    selected_layers=("layer1.2", "layer2.7", "layer3.20", "layer4.2"),
):
    """Compare predictions, logits, and pooled intermediate features."""

    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    for model in models:
        model.eval()

    correct = {name: 0 for name in model_names}
    pair_names = [
        (left_index, right_index, f"{model_names[left_index]}__{model_names[right_index]}")
        for left_index in range(len(models))
        for right_index in range(left_index + 1, len(models))
    ]
    pair_totals = {
        pair_name: {
            "agreement": 0.0,
            "logit_l1": 0.0,
            "logit_cosine": 0.0,
            "symmetric_kl": 0.0,
            "feature_cosine": {layer: 0.0 for layer in selected_layers},
        }
        for _, _, pair_name in pair_names
    }

    seen = 0
    for images, labels in loader:
        remaining = max_samples - seen
        if remaining <= 0:
            break
        images = images[:remaining].to(device, non_blocking=True)
        labels = labels[:remaining].cpu()
        batch_size = labels.size(0)
        outputs = []
        feature_sets = []
        for name, model in zip(model_names, models):
            logits, features = _forward_with_pooled_features(model, images, selected_layers)
            outputs.append(logits)
            feature_sets.append(features)
            correct[name] += int((logits.argmax(dim=1) == labels).sum().item())

        for left_index, right_index, pair_name in pair_names:
            left_logits = outputs[left_index].float()
            right_logits = outputs[right_index].float()
            totals = pair_totals[pair_name]
            totals["agreement"] += float(
                (left_logits.argmax(1) == right_logits.argmax(1)).sum().item()
            )
            totals["logit_l1"] += float(
                (left_logits - right_logits).abs().mean(dim=1).sum().item()
            )
            totals["logit_cosine"] += float(
                F.cosine_similarity(left_logits, right_logits, dim=1).sum().item()
            )
            left_log_prob = F.log_softmax(left_logits, dim=1)
            right_log_prob = F.log_softmax(right_logits, dim=1)
            left_prob = left_log_prob.exp()
            right_prob = right_log_prob.exp()
            symmetric_kl = 0.5 * (
                (left_prob * (left_log_prob - right_log_prob)).sum(dim=1)
                + (right_prob * (right_log_prob - left_log_prob)).sum(dim=1)
            )
            totals["symmetric_kl"] += float(symmetric_kl.sum().item())
            for layer_name in selected_layers:
                left_feature = feature_sets[left_index][layer_name].float()
                right_feature = feature_sets[right_index][layer_name].float()
                totals["feature_cosine"][layer_name] += float(
                    F.cosine_similarity(left_feature, right_feature, dim=1).sum().item()
                )
        seen += batch_size

    if seen == 0:
        raise RuntimeError("Diagnostic loader produced no samples")
    pair_results = {}
    for pair_name, totals in pair_totals.items():
        pair_results[pair_name] = {
            "prediction_agreement": totals["agreement"] / seen,
            "mean_absolute_logit_difference": totals["logit_l1"] / seen,
            "logit_cosine": totals["logit_cosine"] / seen,
            "symmetric_kl": totals["symmetric_kl"] / seen,
            "feature_cosine": {
                layer: value / seen for layer, value in totals["feature_cosine"].items()
            },
        }
    return {
        "sample_count": seen,
        "accuracy": {name: correct[name] / seen for name in model_names},
        "pairs": pair_results,
    }


def gradient_diversity(model_gradients, model_names, model_weights):
    """Measure pairwise cosine, ensemble alignment, and cancellation."""

    flattened = [gradient.detach().float().reshape(-1) for gradient in model_gradients]
    norms = [float(vector.norm().item()) for vector in flattened]
    pairwise = {}
    for left_index in range(len(flattened)):
        for right_index in range(left_index + 1, len(flattened)):
            key = f"{model_names[left_index]}__{model_names[right_index]}"
            pairwise[key] = float(
                F.cosine_similarity(
                    flattened[left_index].unsqueeze(0),
                    flattened[right_index].unsqueeze(0),
                    dim=1,
                    eps=1e-12,
                ).item()
            )

    ensemble = torch.zeros_like(flattened[0])
    weighted_norm_sum = 0.0
    for weight, vector, norm in zip(model_weights, flattened, norms):
        numeric_weight = float(weight)
        ensemble.add_(vector, alpha=numeric_weight)
        weighted_norm_sum += numeric_weight * norm
    ensemble_norm = float(ensemble.norm().item())
    cancellation_ratio = ensemble_norm / (weighted_norm_sum + 1e-12)
    alignment = {
        name: float(
            F.cosine_similarity(
                vector.unsqueeze(0), ensemble.unsqueeze(0), dim=1, eps=1e-12
            ).item()
        )
        for name, vector in zip(model_names, flattened)
    }
    return {
        "norm": {name: norm for name, norm in zip(model_names, norms)},
        "pairwise_cosine": pairwise,
        "ensemble_norm": ensemble_norm,
        "cancellation_ratio": cancellation_ratio,
        "alignment_to_ensemble": alignment,
    }


def uap_statistics(delta, epsilon, saturation_fraction=0.99):
    tensor = delta.detach().float()
    threshold = float(epsilon) * saturation_fraction
    return {
        "linf": float(tensor.abs().max().item()),
        "l2": float(tensor.norm().item()),
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std().item()),
        "saturation_rate": float((tensor.abs() >= threshold).float().mean().item()),
    }


def print_startup_diagnostics(lora_summaries, behavior):
    print("[Diagnostics] LoRA relative update ||DeltaW||/||W||:")
    for model_name, summary in lora_summaries.items():
        relative = summary["relative_update"]
        print(
            f"  {model_name}: mean={relative['mean']:.6e} "
            f"min={relative['min']:.6e} max={relative['max']:.6e}"
        )
    print(f"[Diagnostics] model behavior on {behavior['sample_count']} fixed samples:")
    print(f"  accuracy={behavior['accuracy']}")
    for pair_name, values in behavior["pairs"].items():
        print(
            f"  {pair_name}: agreement={values['prediction_agreement']:.4f} "
            f"logit_l1={values['mean_absolute_logit_difference']:.6f} "
            f"logit_cos={values['logit_cosine']:.6f} "
            f"sym_kl={values['symmetric_kl']:.6f} "
            f"feature_cos={values['feature_cosine']}"
        )
