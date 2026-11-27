"""Online single-adapter LoRA variant for HPSR-UAP.

The base ResNet-152 and one dynamically refreshed LoRA variant contribute
equally to the HPSR objective.  The adapter is rebuilt from its zero-update
initialization every ``R`` UAP steps and trained on synthetic clean/adversarial
pairs using hard pseudo-labels from the frozen base model.
"""

from __future__ import annotations

import copy
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from PSP_UAP_HPSR import compute_prior_weights
from functions import get_data_loader
from loss import (
    get_fooling_rate,
    get_gauss_prior,
    get_jigsaw,
    get_perlin_prior,
    get_rate_of_saturation,
    kd_loss,
    l2_layer_loss,
    l2_layer_loss_weight,
)
from semantic_aug import (
    random_crop_and_resize,
    rotate_fill_prior,
    scaling_transform,
    shuffle_only,
)
from strategy import (
    curriculum_strategy_gauss_resnet152,
    curriculum_strategy_jigsaw_resnet152,
    curriculum_strategy_perlin_resnet152,
)

from .conv_lora import get_lora_parameters, get_named_lora_modules
from .synthetic_dataset import SyntheticClassDataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def capture_rng_state() -> dict[str, object]:
    """Capture all global RNG streams used by the legacy HPSR code."""

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])

#未固定严格确定性算法，cuda算子
def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _synthetic_transform() -> transforms.Compose:
    # Keep pixels in [0, 1]. The UAP is applied in pixel space and the clean
    # and adversarial images are normalized together immediately afterwards.
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
            transforms.ToTensor(),
        ]
    )


def _normalize_imagenet(images: torch.Tensor) -> torch.Tensor:
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images - mean) / std


@dataclass
class LoRARefreshMetrics:
    refresh_index: int
    clean_loss: float
    adversarial_loss: float
    total_loss: float
    clean_agreement: float
    folder_agreement: float


class OnlineLoRATrainer:
    """Own one persistent LoRA RNG stream and refresh one adapter in-place."""

    def __init__(
        self,
        base_model: nn.Module,
        variant_model: nn.Module,
        target_names: list[str],
        data_root: str | Path,
        device: torch.device,
        seed: int,
        batch_size: int,
        inner_steps: int,
        learning_rate: float,
        weight_decay: float,
        clean_weight: float,
        adversarial_weight: float,
        val_fraction: float = 0.2,
    ) -> None:
        if batch_size <= 0 or inner_steps <= 0:
            raise ValueError("LoRA batch size and inner steps must be positive")
        if learning_rate <= 0:
            raise ValueError("LoRA learning rate must be positive")
        if clean_weight < 0 or adversarial_weight < 0:
            raise ValueError("LoRA loss weights must be non-negative")
        weight_sum = clean_weight + adversarial_weight
        if weight_sum <= 0:
            raise ValueError("At least one LoRA loss weight must be positive")

        self.base_model = base_model
        self.variant_model = variant_model
        self.target_names = list(target_names)
        self.device = device
        self.inner_steps = int(inner_steps)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.clean_weight = float(clean_weight) / weight_sum
        self.adversarial_weight = float(adversarial_weight) / weight_sum
        self.refresh_index = 0

        dataset = SyntheticClassDataset(
            data_root,
            split="train",
            transform=_synthetic_transform(),
            val_fraction=val_fraction,
            split_seed=seed,
        )
        self.dataset_summary = dataset.summary()
        self.loader_generator = torch.Generator().manual_seed(seed)
        self.loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=self.loader_generator,
            num_workers=0,
            pin_memory=device.type == "cuda",
            drop_last=False,
        )
        self.loader_iterator = iter(self.loader)

        # Initialize the independent persistent LoRA RNG stream once. HPSR's
        # stream is restored immediately and is never advanced by LoRA work.
        hpsr_state = capture_rng_state()
        seed_all(seed)
        self.lora_rng_state = capture_rng_state()
        restore_rng_state(hpsr_state)

    def _next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            return next(self.loader_iterator)
        except StopIteration:
            self.loader_iterator = iter(self.loader)
            return next(self.loader_iterator)

    def _reset_adapter(self) -> list[nn.Parameter]:
        modules = get_named_lora_modules(self.variant_model, self.target_names)
        for module in modules.values():
            nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))
            nn.init.zeros_(module.lora_B)
        parameters = get_lora_parameters(self.variant_model)
        for parameter in parameters:
            parameter.requires_grad_(True)
            parameter.grad = None
        return parameters

    def refresh(self, delta: torch.Tensor) -> LoRARefreshMetrics:
        """Reset and train the adapter while leaving HPSR RNG untouched."""

        hpsr_rng_state = capture_rng_state()
        restore_rng_state(self.lora_rng_state)
        try:
            self.refresh_index += 1
            parameters = self._reset_adapter()
            optimizer = torch.optim.AdamW(
                parameters,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            pixels, folder_labels = self._next_batch()
            pixels = pixels.to(self.device, non_blocking=True)
            folder_labels = folder_labels.to(self.device, non_blocking=True)
            adversarial_pixels = torch.clamp(
                pixels + delta.detach(),
                min=0.0,
                max=1.0,
            )
            clean_images = _normalize_imagenet(pixels)
            adversarial_images = _normalize_imagenet(adversarial_pixels)

            self.base_model.eval()
            self.variant_model.eval()
            with torch.no_grad():
                base_logits = self.base_model(clean_images)
                pseudo_labels = base_logits.argmax(dim=1)
                folder_agreement = (
                    pseudo_labels.eq(folder_labels).float().mean().item()
                )

            clean_loss = adversarial_loss = total_loss = None
            for _ in range(self.inner_steps):
                optimizer.zero_grad(set_to_none=True)
                clean_logits = self.variant_model(clean_images)
                adversarial_logits = self.variant_model(adversarial_images)
                clean_loss = F.cross_entropy(clean_logits, pseudo_labels)
                adversarial_loss = F.cross_entropy(
                    adversarial_logits,
                    pseudo_labels,
                )
                total_loss = (
                    self.clean_weight * clean_loss
                    + self.adversarial_weight * adversarial_loss
                )
                total_loss.backward()
                optimizer.step()

            with torch.no_grad():
                variant_predictions = self.variant_model(clean_images).argmax(dim=1)
                clean_agreement = (
                    variant_predictions.eq(pseudo_labels).float().mean().item()
                )
            for parameter in parameters:
                parameter.requires_grad_(False)
                parameter.grad = None
            self.variant_model.zero_grad(set_to_none=True)

            metrics = LoRARefreshMetrics(
                refresh_index=self.refresh_index,
                clean_loss=float(clean_loss.detach().item()),
                adversarial_loss=float(adversarial_loss.detach().item()),
                total_loss=float(total_loss.detach().item()),
                clean_agreement=float(clean_agreement),
                folder_agreement=float(folder_agreement),
            )
        finally:
            self.lora_rng_state = capture_rng_state()
            restore_rng_state(hpsr_rng_state)
        return metrics


def _apply_input_transform(
    semantic_delta: torch.Tensor,
    semantic_prior: torch.Tensor,
    semantic_delta_near: torch.Tensor,
    args,
    random_batch: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not args.input_transform:
        return semantic_delta, semantic_prior, semantic_delta_near
    for index in range(semantic_delta.size(0)):
        probability = torch.rand(1).item()
        if probability < 1.0 / 3.0:
            transformed = rotate_fill_prior(
                semantic_delta[index],
                semantic_prior[index],
                semantic_delta_near[index],
                args,
                random_batch,
                device,
            )
        elif probability < 2.0 / 3.0:
            transformed = scaling_transform(
                semantic_delta[index],
                semantic_prior[index],
                semantic_delta_near[index],
                args,
                device,
            )
        else:
            transformed = shuffle_only(
                semantic_delta[index],
                semantic_prior[index],
                semantic_delta_near[index],
                num_block=args.shuffle_block,
            )
        semantic_delta[index], semantic_prior[index], semantic_delta_near[index] = transformed
    return semantic_delta, semantic_prior, semantic_delta_near


def _build_semantic_inputs(
    prior_batch: torch.Tensor,
    deltas: torch.Tensor,
    deltas_near: torch.Tensor,
    args,
    num_copies: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prior = prior_batch.detach().to(device)
    prior_expanded = prior.repeat(num_copies, 1, 1, 1)
    semantic_priors = (prior_expanded + deltas).to(device)
    for index in range(semantic_priors.size(0)):
        semantic_priors[index] = random_crop_and_resize(
            semantic_priors[index].unsqueeze(0),
            prior=prior_batch,
            scale_crop=(0.08, 1.0),
            ratio_crop=(3.0 / 4.0, 4.0 / 3.0),
        ).squeeze(0)
    semantic_delta = semantic_priors.detach() + deltas
    semantic_delta_near = semantic_priors.detach() + deltas_near
    semantic_prior = semantic_priors.detach()
    return _apply_input_transform(
        semantic_delta,
        semantic_prior,
        semantic_delta_near,
        args,
        prior_batch,
        device,
    )


@torch.no_grad()
def _prior_discrepancies(model, inputs, temperature):
    semantic_delta, semantic_prior, semantic_delta_near = inputs
    clean_logits = model(semantic_prior)
    current_logits = model(semantic_delta)
    near_logits = model(semantic_delta_near)
    return (
        kd_loss(current_logits, clean_logits, T=temperature),
        kd_loss(near_logits, clean_logits, T=temperature),
    )


def _one_model_hpsr_losses(
    model,
    prior_inputs,
    prior_args,
    num_copies,
    device,
    sharpness,
    re_weight,
):
    discrepancies = {}
    discrepancies_near = {}
    for prior_name in ("gauss", "jigsaw", "perlin"):
        current, near = _prior_discrepancies(
            model,
            prior_inputs[prior_name],
            prior_args[prior_name].temper,
        )
        discrepancies[prior_name] = current
        discrepancies_near[prior_name] = near

    weights, weights_near = compute_prior_weights(
        discrepancies["gauss"],
        discrepancies["jigsaw"],
        discrepancies["perlin"],
        discrepancies_near["gauss"],
        discrepancies_near["jigsaw"],
        discrepancies_near["perlin"],
        sharpness=sharpness,
    )

    model_loss = torch.zeros((), device=device)
    model_near_loss = torch.zeros((), device=device)
    for prior_name in ("gauss", "jigsaw", "perlin"):
        current_input, clean_input, near_input = prior_inputs[prior_name]
        current_args = prior_args[prior_name]
        if re_weight:
            current_loss = l2_layer_loss_weight(
                model,
                current_input,
                clean_input,
                current_args,
                num_copies,
                device,
            )
            near_loss = l2_layer_loss_weight(
                model,
                near_input,
                clean_input,
                current_args,
                num_copies,
                device,
            )
        else:
            current_loss = l2_layer_loss(model, current_input, current_args, device)
            near_loss = l2_layer_loss(model, near_input, current_args, device)
        model_loss = model_loss + weights[prior_name] * current_loss
        model_near_loss = model_near_loss + weights_near[prior_name] * near_loss
    return model_loss, model_near_loss, weights, weights_near


def _make_leaf_inputs(prior_inputs):
    leaf_inputs = {}
    current_leaves = []
    near_leaves = []
    for prior_name in ("gauss", "jigsaw", "perlin"):
        current_input, clean_input, near_input = prior_inputs[prior_name]
        current_leaf = current_input.detach().requires_grad_(True)
        near_leaf = near_input.detach().requires_grad_(True)
        leaf_inputs[prior_name] = (current_leaf, clean_input.detach(), near_leaf)
        current_leaves.append(current_leaf)
        near_leaves.append(near_leaf)
    return leaf_inputs, current_leaves, near_leaves


def _accumulate_gradients(accumulator, gradients, weight):
    if accumulator is None:
        return [weight * gradient.detach() for gradient in gradients]
    for index, gradient in enumerate(gradients):
        accumulator[index].add_(gradient.detach(), alpha=weight)
    return accumulator


def psp_uap_online(
    base_model: nn.Module,
    variant_model: nn.Module,
    lora_trainer: OnlineLoRATrainer,
    args,
    device: torch.device,
) -> torch.Tensor:
    """Train one UAP with the base and one online LoRA model at equal weight."""

    if args.prior != "hybrid":
        raise ValueError("Online LoRA-HPSR currently supports --prior hybrid only")
    if args.lora_refresh_interval <= 0:
        raise ValueError("--lora_refresh_interval must be positive")

    models = [base_model.to(device).eval(), variant_model.to(device).eval()]
    model_names = ("base", "online_lora")
    model_weights = (0.5, 0.5)
    for model in models:
        model.requires_grad_(False)

    max_iter = int(args.max_iter)
    xi_min, xi_max = -args.epsilon, args.epsilon
    delta = (xi_min - xi_max) * torch.rand(
        (1, 3, args.delta_size, args.delta_size),
        device=device,
    ) + xi_max
    delta.requires_grad_(True)
    prev_grad = torch.zeros_like(delta)
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    print(f"Model ensemble: base=0.5, online_lora=0.5; refresh R={args.lora_refresh_interval}")

    # This is the same loader and base-only early-stopping signal as HPSR.
    val_loader, _ = get_data_loader(
        args.val_dataset_name,
        args.data_path,
        args.surrogate_model,
        batch_size=args.batch_size,
    )

    gauss_args = copy.deepcopy(args)
    jigsaw_args = copy.deepcopy(args)
    perlin_args = copy.deepcopy(args)
    prior_args = {
        "gauss": gauss_args,
        "jigsaw": jigsaw_args,
        "perlin": perlin_args,
    }

    sat_threshold = 0.00001
    sat_min = 0.5
    sat = 0.0
    sat_should_rescale = False
    iter_since_last_fooling = 0
    base_no_improve_count = 0
    variant_no_improve_count = 0
    best_base_fooling_rate = 0.0
    best_variant_fooling_rate = 0.0

    output_dir = Path(args.output_dir)
    checkpoint_dir = (
        output_dir
        / "midState"
        / (
            f"model={args.surrogate_model}_time={args.run_timestamp}_"
            "stop=base_and_lora"
        )
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint directory: {checkpoint_dir}")

    for iteration_index in tqdm(range(max_iter), desc="Online-LoRA-HPSR"):
        iter_num = iteration_index + 1
        iter_since_last_fooling += 1

        if iteration_index % args.lora_refresh_interval == 0:
            metrics = lora_trainer.refresh(delta)
            print(
                f"[LoRA refresh {metrics.refresh_index} @ UAP iter {iter_num}] "
                f"clean={metrics.clean_loss:.6f} adv={metrics.adversarial_loss:.6f} "
                f"total={metrics.total_loss:.6f} "
                f"clean_agreement={100 * metrics.clean_agreement:.2f}% "
                f"folder_agreement={100 * metrics.folder_agreement:.2f}%"
            )

        optimizer.zero_grad(set_to_none=True)
        # Match the ResNet-152 hybrid curriculum used by the baseline.
        gauss_args = curriculum_strategy_gauss_resnet152(iter_num, gauss_args)
        jigsaw_args = curriculum_strategy_jigsaw_resnet152(iter_num, jigsaw_args)
        perlin_args = curriculum_strategy_perlin_resnet152(iter_num, perlin_args)
        prior_args = {
            "gauss": gauss_args,
            "jigsaw": jigsaw_args,
            "perlin": perlin_args,
        }
        gauss_batch = get_gauss_prior(args=gauss_args)
        jigsaw_batch = get_jigsaw(delta, jigsaw_args, filter=True)
        perlin_batch = get_perlin_prior(args=perlin_args)
        if gauss_batch is None or jigsaw_batch is None or perlin_batch is None:
            raise RuntimeError("Failed to generate one or more hybrid priors")

        deltas = delta.repeat(args.num_copies * gauss_batch.size(0), 1, 1, 1)
        delta_near = delta - args.neighbor_step * prev_grad.sign()
        deltas_near = delta_near.repeat(
            args.num_copies * gauss_batch.size(0),
            1,
            1,
            1,
        )
        prior_inputs = {
            "gauss": _build_semantic_inputs(
                gauss_batch,
                deltas,
                deltas_near,
                gauss_args,
                args.num_copies,
                device,
            ),
            "jigsaw": _build_semantic_inputs(
                jigsaw_batch,
                deltas,
                deltas_near,
                jigsaw_args,
                args.num_copies,
                device,
            ),
            "perlin": _build_semantic_inputs(
                perlin_batch,
                deltas,
                deltas_near,
                perlin_args,
                args.num_copies,
                device,
            ),
        }

        ensemble_current_grads = None
        ensemble_near_grads = None
        model_loss_values = []
        model_near_loss_values = []
        for name, model, member_weight in zip(model_names, models, model_weights):
            leaf_inputs, current_leaves, near_leaves = _make_leaf_inputs(prior_inputs)
            model_loss, model_near_loss, weights, weights_near = _one_model_hpsr_losses(
                model,
                leaf_inputs,
                prior_args,
                args.num_copies,
                device,
                args.sharpness,
                args.re_weight,
            )
            current_grads = torch.autograd.grad(model_loss, current_leaves)
            near_grads = torch.autograd.grad(model_near_loss, near_leaves)
            ensemble_current_grads = _accumulate_gradients(
                ensemble_current_grads,
                current_grads,
                member_weight,
            )
            ensemble_near_grads = _accumulate_gradients(
                ensemble_near_grads,
                near_grads,
                member_weight,
            )
            model_loss_values.append(model_loss.detach())
            model_near_loss_values.append(model_near_loss.detach())
            print(
                f"[{name}] loss={model_loss.item():.6f} "
                f"near={model_near_loss.item():.6f} "
                f"weights={weights} near_weights={weights_near}"
            )
            del leaf_inputs, current_leaves, near_leaves
            del current_grads, near_grads, model_loss, model_near_loss

        loss = 0.5 * model_loss_values[0] + 0.5 * model_loss_values[1]
        loss_near = 0.5 * model_near_loss_values[0] + 0.5 * model_near_loss_values[1]
        difference_sign = float(torch.sign(loss - loss_near).item())
        current_coefficient = 1.0 + args.alpha * difference_sign
        near_coefficient = -args.alpha * difference_sign
        loss_total = loss + args.alpha * torch.abs(loss - loss_near)
        print(
            f"ensemble loss_total={loss_total.item():.6f}, "
            f"loss={loss.item():.6f}, near={loss_near.item():.6f}"
        )

        backward_tensors = []
        backward_gradients = []
        for prior_index, prior_name in enumerate(("gauss", "jigsaw", "perlin")):
            current_input, _, near_input = prior_inputs[prior_name]
            backward_tensors.extend((current_input, near_input))
            backward_gradients.extend(
                (
                    current_coefficient * ensemble_current_grads[prior_index],
                    near_coefficient * ensemble_near_grads[prior_index],
                )
            )
        torch.autograd.backward(backward_tensors, backward_gradients)
        if delta.grad is None:
            raise RuntimeError("UAP gradient is None")
        prev_grad = delta.grad.detach().clone()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        sat_previous = sat
        sat = get_rate_of_saturation(delta.detach().cpu().numpy(), xi_max)
        if abs(sat - sat_previous) < sat_threshold and sat > sat_min:
            sat_should_rescale = True

        if args.checkpoint_interval > 0 and iteration_index % args.checkpoint_interval == 0:
            checkpoint_path = checkpoint_dir / (
                f"{args.surrogate_model}_{args.prior}_online_lora_"
                f"R{args.lora_refresh_interval}_iter_{iteration_index}.npy"
            )
            np.save(checkpoint_path, delta.detach().cpu().numpy())

        if iter_since_last_fooling > 400 or (
            sat_should_rescale and iter_since_last_fooling > 200
        ):
            iter_since_last_fooling = 0
            current_base_fooling_rate = get_fooling_rate(
                base_model,
                torch.clamp(delta, xi_min, xi_max),
                val_loader,
                device,
            )
            current_variant_fooling_rate = get_fooling_rate(
                variant_model,
                torch.clamp(delta, xi_min, xi_max),
                val_loader,
                device,
            )
            print(f"Latest base fooling rate: {current_base_fooling_rate}")
            print(
                "Latest online-LoRA fooling rate: "
                f"{current_variant_fooling_rate}"
            )

            # Preserve legacy HPSR semantics: these are cumulative counts,
            # not consecutive-patience counters, so a new best does not reset
            # either count.
            if current_base_fooling_rate > best_base_fooling_rate:
                best_base_fooling_rate = current_base_fooling_rate
                print(
                    "Best base fooling rate thus far: "
                    f"{best_base_fooling_rate}"
                )
            else:
                base_no_improve_count += 1

            if current_variant_fooling_rate > best_variant_fooling_rate:
                best_variant_fooling_rate = current_variant_fooling_rate
                print(
                    "Best online-LoRA fooling rate thus far: "
                    f"{best_variant_fooling_rate}"
                )
            else:
                variant_no_improve_count += 1

            print(
                "Cumulative no-improvement counts: "
                f"base={base_no_improve_count}, "
                f"online_lora={variant_no_improve_count}, "
                f"patience={args.patience_interval}"
            )
            if (
                base_no_improve_count >= args.patience_interval
                and variant_no_improve_count >= args.patience_interval
            ):
                print(
                    "Early stopping: both base and online-LoRA cumulative "
                    "no-improvement counts reached patience."
                )
                break

        if sat_should_rescale:
            with torch.no_grad():
                if base_no_improve_count < args.patience_interval - 1:
                    delta.div_(2.0)
                else:
                    delta.mul_(0.8)
            sat_should_rescale = False

    # Match the original HPSR output behavior: save the UAP at the stopping
    # iteration rather than selecting a separate best checkpoint.
    return delta.detach().clone()


__all__ = [
    "OnlineLoRATrainer",
    "capture_rng_state",
    "psp_uap_online",
    "restore_rng_state",
    "seed_all",
]
