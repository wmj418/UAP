"""Evaluate whether the medium difficulty rank is balanced across three priors."""

import argparse
import csv
import os
import random
from types import SimpleNamespace

import numpy as np
import torch

import Plot_Mid_disturbution as base
from prior_assignment_balance import PRIORS, analyze_prior_assignment_balance


DEFAULT_UAP_DIR = "/mnt/experiment_data/tanzhi/PSP_UAP/Plot/delta"
DEFAULT_OUTPUT_DIR = "/mnt/experiment_data/tanzhi/UAP_DATA"

# HPSR curriculum parameters (match PSP_HPSR_strategy.py)
CURRICULUM_ARGS = SimpleNamespace(
    prior_batch=1, std=10, fre=1, gauss_t0=400, gauss_gamma=10,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bootstrap prior balance of easy/medium/hard KL ranks"
    )
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--stage-interval", type=int, default=400)
    parser.add_argument("--base-prior-batch", type=int, default=1)
    parser.add_argument("--model", default="alexnet", choices=["alexnet","vgg16","vgg19","resnet152","googlenet"])
    parser.add_argument("--uap-dir", default=DEFAULT_UAP_DIR)
    parser.add_argument("--uap-step", type=int, default=100)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def checkpoint_for_iteration(iteration, step):
    one_based = iteration + 1
    return ((one_based + step - 1) // step) * step


def required_checkpoints(iterations, step):
    last = checkpoint_for_iteration(iterations - 1, step)
    return list(range(step, last + 1, step))


def validate_uap_files(directory, iterations, step):
    checkpoints = required_checkpoints(iterations, step)
    missing = [
        os.path.join(directory, f"delta_iter_{checkpoint}.npy")
        for checkpoint in checkpoints
        if not os.path.isfile(
            os.path.join(directory, f"delta_iter_{checkpoint}.npy")
        )
    ]
    if missing:
        raise FileNotFoundError("Missing UAP files:\n  " + "\n  ".join(missing))
    return checkpoints


def load_centered_uap(path, device):
    uap = np.load(path).astype(np.float32)
    if uap.ndim == 4:
        if uap.shape[0] != 1:
            raise ValueError(f"Expected one UAP in {path}, got {uap.shape}")
        uap = uap[0]
    if uap.ndim != 3:
        raise ValueError(f"Expected CHW/HWC UAP in {path}, got {uap.shape}")
    if uap.shape[0] != 3 and uap.shape[-1] == 3:
        uap = np.transpose(uap, (2, 0, 1))
    if uap.shape[0] != 3:
        raise ValueError(f"Expected three UAP channels in {path}, got {uap.shape}")

    # Stored UAPs use approximately [-epsilon/255, epsilon/255].
    if np.max(np.abs(uap)) <= 1.0:
        uap = uap * 255.0
    return torch.from_numpy(np.ascontiguousarray(uap)).unsqueeze(0).to(device)


class UAPLoader:
    def __init__(self, directory, step, device):
        self.directory = directory
        self.step = step
        self.device = device
        self.checkpoint = None
        self.uap = None

    def for_iteration(self, iteration):
        checkpoint = checkpoint_for_iteration(iteration, self.step)
        if checkpoint != self.checkpoint:
            path = os.path.join(self.directory, f"delta_iter_{checkpoint}.npy")
            self.uap = load_centered_uap(path, self.device)
            self.checkpoint = checkpoint
            print(f"UAP switch: delta_iter_{checkpoint}.npy")
        return self.uap


def model_input(centered_pixels):
    pixels_01 = torch.clamp((centered_pixels + 127.5) / 255.0, 0.0, 1.0)
    return base.IMAGENET_NORM(pixels_01)


def save_assignment_history(assignments, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["iteration", *PRIORS])
        for iteration, row in enumerate(assignments, start=1):
            writer.writerow([iteration, *row])
    print(f"Saved to {output_path}")


def main():
    cli = parse_args()
    if cli.iterations < 20:
        raise ValueError("--iterations must be at least 20")
    if cli.stage_interval < 1 or cli.uap_step < 1:
        raise ValueError("stage interval and UAP step must be positive")
    if cli.base_prior_batch < 1:
        raise ValueError("base prior batch must be at least 1")

    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cli.seed)

    # UAP directory per surrogate model
    uap_dir = os.path.join(cli.uap_dir, cli.model)
    checkpoints = validate_uap_files(uap_dir, cli.iterations, cli.uap_step)
    print(f"Model: {cli.model}, UAP dir: {uap_dir}")
    print(f"UAP checkpoints: {checkpoints}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load surrogate model
    model_fn = getattr(base.models, cli.model)
    model = model_fn(pretrained=True).to(device).eval()
    uap_loader = UAPLoader(uap_dir, cli.uap_step, device)
    assignments = []

    # HPSR-style curriculum: separate args per prior, updated each iteration
    import copy
    args_gauss = SimpleNamespace(prior_batch=cli.base_prior_batch, std=10, gauss_t0=400, gauss_gamma=10)
    args_jigsaw = SimpleNamespace(prior_batch=cli.base_prior_batch, fre=1)
    args_perlin = SimpleNamespace(prior_batch=cli.base_prior_batch, perlin_scale=120, gauss_t0=400, gauss_gamma=10)

    for iteration in range(cli.iterations):
        # Apply HPSR curriculum strategies
        args_gauss = base.curriculum_strategy_gauss(iteration, copy.deepcopy(args_gauss))
        args_jigsaw = base.curriculum_strategy_jigsaw(iteration, copy.deepcopy(args_jigsaw))
        args_perlin = base.curriculum_strategy_perlin(iteration, copy.deepcopy(args_perlin))

        uap = uap_loader.for_iteration(iteration)

        gauss = base.get_gauss_prior_with_tools(args_gauss).to(device)
        jigsaw = base.get_jigsaw_prior_with_tools(args_jigsaw).to(device)
        perlin = base.get_perlin_prior_with_tools(args_perlin).to(device)
        clean_batches = {"Gauss": gauss, "Jigsaw": jigsaw, "Perlin": perlin}

        mean_kl = {}
        with torch.inference_mode():
            for prior in PRIORS:
                clean = clean_batches[prior]
                adversarial = torch.clamp(clean + uap, -127.5, 127.5)
                clean_logits = model(model_input(clean))
                adversarial_logits = model(model_input(adversarial))
                kl = base.sample_kl(adversarial_logits, clean_logits)
                mean_kl[prior] = float(kl.mean())

        ranked = sorted(mean_kl, key=mean_kl.get, reverse=True)
        difficulty_by_prior = {
            ranked[0]: "easy",
            ranked[1]: "medium",
            ranked[2]: "hard",
        }
        assignments.append([difficulty_by_prior[prior] for prior in PRIORS])

        del gauss, jigsaw, perlin
        if torch.cuda.is_available() and (iteration + 1) % 100 == 0:
            torch.cuda.empty_cache()
        if (iteration + 1) % 100 == 0 or iteration == 0:
            print(
                f"Iteration {iteration + 1}/{cli.iterations}: "
                f"G(std={args_gauss.std},b={args_gauss.prior_batch}) "
                f"J(fre={args_jigsaw.fre},b={args_jigsaw.prior_batch}) "
                f"P(scale={args_perlin.perlin_scale},b={args_perlin.prior_batch}) "
                f"ranking={ranked}"
            )

    os.makedirs(cli.output_dir, exist_ok=True)
    output_prefix = os.path.join(cli.output_dir, f"medium_prior_balance_{cli.model}")
    save_assignment_history(assignments, f"{output_prefix}_assignments.csv")
    analyze_prior_assignment_balance(
        assignments,
        save_prefix=output_prefix,
        n_bootstrap=5000,
        equivalence_margin=0.05,
        random_state=cli.seed,
    )


if __name__ == "__main__":
    main()
