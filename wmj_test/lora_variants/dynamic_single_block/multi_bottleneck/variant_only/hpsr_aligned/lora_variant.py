"""LoRA-only code used by the HPSR-aligned UAP loop.

The UAP algorithm intentionally knows only that ``controller.model`` is the
surrogate model and that ``refresh_for_uap_iteration`` may update it.  All
adapter construction, block sampling, synthetic-data loading and inner-loop
training stay in this module or in the existing multi-bottleneck trainer.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass

import torch
import torch.nn as nn

from .....conv_lora import count_lora_parameters, register_conv_lora
from .....online_hpsr import capture_rng_state, restore_rng_state, seed_all
from ....targets import STAGE_BLOCKS, all_target_names
from ...trainer import DynamicMultiBottleneckTrainer, MultiRefreshMetrics
from .model_layer_strategies import get_model_layer_strategy


@dataclass
class DynamicLoRAVariantController:
    """Own the current LoRA model and refresh it every configured R steps."""

    base_model: nn.Module
    model: nn.Module
    trainer: DynamicMultiBottleneckTrainer
    refresh_interval: int

    def refresh_for_uap_iteration(
        self,
        iteration_index: int,
        delta: torch.Tensor,
    ) -> MultiRefreshMetrics | None:
        if iteration_index % self.refresh_interval != 0:
            return None
#通过trainer刷新 LoRA 
        metrics = self.trainer.refresh(delta)
        print(
            f"[LoRA refresh {metrics.refresh_index} @ UAP iter {iteration_index + 1}] "
            f"blocks={','.join(metrics.active_blocks)} "
            f"targets={','.join(metrics.target_names)} "
            f"active_params={metrics.active_parameters:,} "
            f"clean={metrics.clean_loss:.6f} "
            f"adv={metrics.adversarial_loss:.6f} "
            f"total={metrics.total_loss:.6f}"
        )
        return metrics


def build_lora_variant(
    base_model: nn.Module,
    args,
    device: torch.device,
) -> DynamicLoRAVariantController:
    """Copy the HPSR surrogate, register LoRA and build its inner trainer."""

    if args.lora_refresh_interval <= 0:
        raise ValueError("--lora_refresh_interval must be positive")

    # LoRA setup must not advance the random stream used by original HPSR.
    hpsr_rng_state = capture_rng_state()
    seed_all(args.seed)
    try:
        variant_model = copy.deepcopy(base_model)
        layer_strategy = get_model_layer_strategy(args.surrogate_model)
        if layer_strategy is None:
            # Preserve the existing ResNet-152 registration path exactly.
            target_names = all_target_names(variant_model)
        else:
            target_names = list(layer_strategy.validate_model(variant_model))

        register_conv_lora(#然后给候选卷积注册 LoRA
            variant_model,
            target_names,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
        )
        variant_model.to(device).eval().requires_grad_(False)

        trainer_arguments = dict(
            base_model=base_model,
            variant_model=variant_model,
            all_target_names=target_names,
            data_root=args.synthetic_data_root,
            device=device,
            seed=args.seed,
            batch_size=args.lora_batch_size,
            inner_steps=args.lora_inner_steps,
            learning_rate=args.lora_lr,
            weight_decay=args.lora_weight_decay,
            clean_weight=args.lora_clean_weight,
            adversarial_weight=args.lora_adversarial_weight,
            val_fraction=args.synthetic_val_fraction,
            probe_batch_size=args.probe_batch_size,
            probe_interval=args.probe_interval,
        )
        if layer_strategy is None:
            # Do not pass any new selection option to the ResNet-152 trainer.
            trainer = DynamicMultiBottleneckTrainer(**trainer_arguments)
        else:
            trainer = DynamicMultiBottleneckTrainer(
                **trainer_arguments,
                selection_strategy=layer_strategy,
            )
    finally:
        restore_rng_state(hpsr_rng_state)

    print("Synthetic train dataset:", json.dumps(trainer.dataset_summary, ensure_ascii=False))
    print("Synthetic fixed probe:", json.dumps(trainer.probe_summary, ensure_ascii=False))
    if layer_strategy is None:
        print(
            "HPSR-aligned Dynamic LoRA: "
            f"model={args.surrogate_model}, strategy=legacy_resnet152, "
            f"eligible_stages={dict(STAGE_BLOCKS)}, "
            f"registered_targets={len(target_names)}, "
            f"registered_parameters={count_lora_parameters(variant_model):,}, "
            f"rank={args.lora_rank}, lora_alpha={args.lora_alpha}, "
            f"K={args.lora_inner_steps}, R={args.lora_refresh_interval}"
        )
    else:
        print(
            "HPSR-aligned Dynamic LoRA: "
            f"model={args.surrogate_model}, strategy=model_specific, "
            f"registered_targets={len(target_names)}, "
            f"always_active_units={layer_strategy.always_active_units}, "
            f"sampled_units={layer_strategy.sampled_units}, "
            f"sampled_unit_count={layer_strategy.sampled_unit_count}, "
            f"registered_parameters={count_lora_parameters(variant_model):,}, "
            f"rank={args.lora_rank}, lora_alpha={args.lora_alpha}, "
            f"K={args.lora_inner_steps}, R={args.lora_refresh_interval}"
        )

    return DynamicLoRAVariantController(
        base_model=base_model,
        model=variant_model,
        trainer=trainer,
        refresh_interval=args.lora_refresh_interval,
    )


__all__ = ["DynamicLoRAVariantController", "build_lora_variant"]
