"""VGG16 feature-coverage analysis with an adaptive doubling curriculum."""

import argparse
import os
from types import SimpleNamespace

import numpy as np
import torch

import feature_coverage_revised as base
from adaptive_curriculum import advance_curriculum, expected_samples_per_prior
from comprehensive_feature_coverage import analyze_comprehensive_coverage


DEFAULT_OUTPUT_DIR = "/mnt/experiment_data/tanzhi/UAP_DATA"
DEFAULT_UAP_PATH = (
    "/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/"
    "VGG16/TRM_UAP_HPSR_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_"
    "seed=123_lambda=1.0_prior=hybrid.npy"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Feature coverage with synchronized difficulty/sample doubling"
    )
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--stage-interval", type=int, default=400)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--uap-path", default=DEFAULT_UAP_PATH)
    parser.add_argument("--skip-tsne", action="store_true")
    return parser.parse_args()


def make_curriculum_states():
    # Independent, persistent states are required for an accumulating curriculum.
    return {
        "Gauss": SimpleNamespace(prior_batch=1, std=10),
        "Jigsaw": SimpleNamespace(prior_batch=1, fre=1),
        "Perlin": SimpleNamespace(prior_batch=1, perlin_scale=120),
    }


def print_stage(iteration, states):
    print(
        f"Curriculum stage @ {iteration}: "
        f"Gauss(std={states['Gauss'].std}, batch={states['Gauss'].prior_batch}); "
        f"Jigsaw(fre={states['Jigsaw'].fre}, batch={states['Jigsaw'].prior_batch}); "
        f"Perlin(scale={states['Perlin'].perlin_scale:g}, "
        f"batch={states['Perlin'].prior_batch})"
    )


def load_uap(path, device):
    uap = np.load(path).astype(np.float32)
    if uap.ndim == 4:
        uap = uap[0]
    return torch.from_numpy(uap).unsqueeze(0).to(device)


def main():
    cli = parse_args()
    if cli.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if cli.stage_interval < 1:
        raise ValueError("--stage-interval must be at least 1")

    samples_per_prior = expected_samples_per_prior(
        cli.iterations, cli.stage_interval
    )
    print(
        f"Plan: {cli.iterations} iterations, stage interval={cli.stage_interval}, "
        f"expected samples={samples_per_prior} per prior "
        f"({3 * samples_per_prior} total)."
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = base.models.vgg16(pretrained=True).to(device).eval()
    extractor = base.FeatureExtractor(model)
    uap = load_uap(cli.uap_path, device)

    states = make_curriculum_states()
    print_stage(0, states)
    features, labels, kl_values = [], [], []

    for iteration in range(cli.iterations):
        changed = advance_curriculum(iteration, states, cli.stage_interval)
        if changed:
            print_stage(iteration, states)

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
            save_prefix=os.path.join(cli.output_dir, "feature_tsne_adaptive"),
        )

    analyze_comprehensive_coverage(
        features,
        labels,
        kl_values,
        save_prefix=os.path.join(
            cli.output_dir, "feature_coverage_adaptive_comprehensive"
        ),
    )


if __name__ == "__main__":
    main()
