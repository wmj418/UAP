"""Feature coverage with an adaptive prior curriculum and checkpointed UAPs."""

import argparse
import os
from types import SimpleNamespace

import numpy as np
import torch

import feature_coverage_revised as base
from adaptive_curriculum import advance_curriculum, expected_samples_per_prior
from comprehensive_feature_coverage import analyze_comprehensive_coverage


DEFAULT_OUTPUT_DIR = "/mnt/experiment_data/tanzhi/UAP_DATA"
DEFAULT_UAP_DIR = "/mnt/experiment_data/tanzhi/PSP_UAP/Plot/delta"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze feature coverage using the UAP from each checkpoint"
    )
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--stage-interval", type=int, default=400)
    parser.add_argument("--uap-dir", default=DEFAULT_UAP_DIR)
    parser.add_argument("--uap-step", type=int, default=100)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-tsne", action="store_true")
    return parser.parse_args()


def make_curriculum_states():
    return {
        "Gauss": SimpleNamespace(prior_batch=1, std=10),
        "Jigsaw": SimpleNamespace(prior_batch=1, fre=1),
        "Perlin": SimpleNamespace(prior_batch=1, perlin_scale=120),
    }


def print_curriculum_stage(iteration, states):
    print(
        f"Curriculum stage @ {iteration}: "
        f"Gauss(std={states['Gauss'].std}, batch={states['Gauss'].prior_batch}); "
        f"Jigsaw(fre={states['Jigsaw'].fre}, batch={states['Jigsaw'].prior_batch}); "
        f"Perlin(scale={states['Perlin'].perlin_scale:g}, "
        f"batch={states['Perlin'].prior_batch})"
    )


def checkpoint_for_iteration(iteration, step=100):
    """Map zero-based analysis iteration to the next one-based UAP checkpoint."""
    if iteration < 0:
        raise ValueError("iteration must be non-negative")
    if step < 1:
        raise ValueError("step must be positive")
    one_based_iteration = iteration + 1
    return ((one_based_iteration + step - 1) // step) * step


def required_checkpoints(iterations, step=100):
    if iterations < 1:
        return []
    return list(range(step, checkpoint_for_iteration(iterations - 1, step) + 1, step))


def uap_path(uap_dir, checkpoint):
    return os.path.join(uap_dir, f"delta_iter_{checkpoint}.npy")


def validate_uap_files(uap_dir, iterations, step):
    checkpoints = required_checkpoints(iterations, step)
    missing = [
        uap_path(uap_dir, checkpoint)
        for checkpoint in checkpoints
        if not os.path.isfile(uap_path(uap_dir, checkpoint))
    ]
    if missing:
        formatted = "\n  ".join(missing)
        raise FileNotFoundError(f"Missing UAP checkpoints:\n  {formatted}")
    return checkpoints


def load_uap_checkpoint(path, device):
    uap = np.load(path).astype(np.float32)
    if uap.ndim == 4:
        if uap.shape[0] != 1:
            raise ValueError(f"Expected one UAP in {path}, got shape {uap.shape}")
        uap = uap[0]
    if uap.ndim != 3:
        raise ValueError(f"Expected a 3D CHW/HWC UAP in {path}, got shape {uap.shape}")
    if uap.shape[0] != 3 and uap.shape[-1] == 3:
        uap = np.transpose(uap, (2, 0, 1))
    if uap.shape[0] != 3:
        raise ValueError(f"Expected three channels in {path}, got shape {uap.shape}")
    return torch.from_numpy(np.ascontiguousarray(uap)).unsqueeze(0).to(device)


class UAPCheckpointLoader:
    """Keep only the active checkpoint on the selected device."""

    def __init__(self, directory, step, device):
        self.directory = directory
        self.step = step
        self.device = device
        self.active_checkpoint = None
        self.active_uap = None

    def for_iteration(self, iteration):
        checkpoint = checkpoint_for_iteration(iteration, self.step)
        if checkpoint != self.active_checkpoint:
            path = uap_path(self.directory, checkpoint)
            self.active_uap = load_uap_checkpoint(path, self.device)
            self.active_checkpoint = checkpoint
            print(
                f"UAP switch @ analysis iteration {iteration + 1}: "
                f"delta_iter_{checkpoint}.npy"
            )
        return self.active_uap


def main():
    cli = parse_args()
    if cli.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if cli.stage_interval < 1:
        raise ValueError("--stage-interval must be at least 1")
    if cli.uap_step < 1:
        raise ValueError("--uap-step must be at least 1")

    checkpoints = validate_uap_files(cli.uap_dir, cli.iterations, cli.uap_step)
    samples_per_prior = expected_samples_per_prior(
        cli.iterations, cli.stage_interval
    )
    print(
        f"Plan: iterations={cli.iterations}, UAP checkpoints={checkpoints}, "
        f"expected samples={samples_per_prior} per prior "
        f"({3 * samples_per_prior} total)."
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = base.models.vgg16(pretrained=True).to(device).eval()
    extractor = base.FeatureExtractor(model)
    uap_loader = UAPCheckpointLoader(cli.uap_dir, cli.uap_step, device)

    states = make_curriculum_states()
    print_curriculum_stage(0, states)
    features, labels, kl_values = [], [], []

    for iteration in range(cli.iterations):
        if advance_curriculum(iteration, states, cli.stage_interval):
            print_curriculum_stage(iteration, states)
        uap = uap_loader.for_iteration(iteration)

        gauss = base.get_gauss_prior_with_tools(states["Gauss"]).to(device)
        jigsaw = base.get_jigsaw_prior_with_tools(states["Jigsaw"]).to(device)
        perlin = base.get_perlin_prior_with_tools(states["Perlin"]).to(device)

        gauss_adv = torch.clamp(gauss + uap, -127.5, 127.5)
        jigsaw_adv = torch.clamp(jigsaw + uap, -127.5, 127.5)
        perlin_adv = torch.clamp(perlin + uap, -127.5, 127.5)

        with torch.inference_mode():
            feature_gauss = extractor(gauss).cpu().numpy()
            feature_jigsaw = extractor(jigsaw).cpu().numpy()
            feature_perlin = extractor(perlin).cpu().numpy()

            kl_gauss = base.sample_kl(model(gauss_adv), model(gauss)).cpu().numpy()
            kl_jigsaw = base.sample_kl(model(jigsaw_adv), model(jigsaw)).cpu().numpy()
            kl_perlin = base.sample_kl(model(perlin_adv), model(perlin)).cpu().numpy()

        features.extend([feature_gauss, feature_jigsaw, feature_perlin])
        labels.extend(["Gauss"] * feature_gauss.shape[0])
        labels.extend(["Jigsaw"] * feature_jigsaw.shape[0])
        labels.extend(["Perlin"] * feature_perlin.shape[0])
        kl_values.extend([kl_gauss, kl_jigsaw, kl_perlin])

        del gauss, jigsaw, perlin, gauss_adv, jigsaw_adv, perlin_adv
        if torch.cuda.is_available() and (iteration + 1) % 100 == 0:
            torch.cuda.empty_cache()
        if (iteration + 1) % 100 == 0 or iteration == 0:
            print(f"Iteration {iteration + 1}/{cli.iterations} done.")

    os.makedirs(cli.output_dir, exist_ok=True)
    if not cli.skip_tsne:
        base.plot_tsne_by_kl(
            features,
            labels,
            kl_values,
            save_prefix=os.path.join(cli.output_dir, "feature_tsne_dynamic_uap"),
        )

    analyze_comprehensive_coverage(
        features,
        labels,
        kl_values,
        save_prefix=os.path.join(
            cli.output_dir, "feature_coverage_dynamic_uap_comprehensive"
        ),
    )


if __name__ == "__main__":
    main()
