"""Compare explicit easy/medium/hard synthetic-prior groups with dynamic UAPs."""

import argparse
import os
from types import SimpleNamespace

import torch

import feature_coverage_revised as base
from prior_group_feature_richness import analyze_prior_group_richness
from run_feature_coverage_dynamic_uap import UAPCheckpointLoader, validate_uap_files


DEFAULT_OUTPUT_DIR = "/mnt/experiment_data/tanzhi/UAP_DATA"
DEFAULT_UAP_DIR = "/mnt/experiment_data/tanzhi/PSP_UAP/Plot/delta"
DIFFICULTIES = ("easy", "medium", "hard")

# Parameters follow the doubling relation already used by the current project.
DIFFICULTY_SETTINGS = {
    "easy": {"gauss_std": 10, "jigsaw_fre": 1, "perlin_scale": 120},
    "medium": {"gauss_std": 20, "jigsaw_fre": 2, "perlin_scale": 60},
    "hard": {"gauss_std": 40, "jigsaw_fre": 4, "perlin_scale": 30},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Feature richness of explicit prior difficulty groups"
    )
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--prior-batch", type=int, default=1)
    parser.add_argument("--uap-dir", default=DEFAULT_UAP_DIR)
    parser.add_argument("--uap-step", type=int, default=100)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def difficulty_for_iteration(iteration):
    """Cycle difficulty so every UAP interval contains all three groups."""
    if iteration < 0:
        raise ValueError("iteration must be non-negative")
    return DIFFICULTIES[iteration % len(DIFFICULTIES)]


def states_for_difficulty(difficulty, prior_batch):
    settings = DIFFICULTY_SETTINGS[difficulty]
    return {
        "Gauss": SimpleNamespace(
            prior_batch=prior_batch,
            std=settings["gauss_std"],
        ),
        "Jigsaw": SimpleNamespace(
            prior_batch=prior_batch,
            fre=settings["jigsaw_fre"],
        ),
        "Perlin": SimpleNamespace(
            prior_batch=prior_batch,
            perlin_scale=settings["perlin_scale"],
        ),
    }


def print_design(iterations, prior_batch):
    rounds = {
        difficulty: sum(
            difficulty_for_iteration(index) == difficulty
            for index in range(iterations)
        )
        for difficulty in DIFFICULTIES
    }
    print("Explicit prior-group design:")
    for difficulty in DIFFICULTIES:
        settings = DIFFICULTY_SETTINGS[difficulty]
        samples_per_prior = rounds[difficulty] * prior_batch
        print(
            f"  {difficulty:<6}: rounds={rounds[difficulty]}, "
            f"samples/prior={samples_per_prior}, "
            f"std={settings['gauss_std']}, fre={settings['jigsaw_fre']}, "
            f"scale={settings['perlin_scale']}"
        )


def main():
    cli = parse_args()
    if cli.iterations < 3:
        raise ValueError("--iterations must be at least 3")
    if cli.prior_batch < 1:
        raise ValueError("--prior-batch must be at least 1")
    if cli.uap_step < 1:
        raise ValueError("--uap-step must be at least 1")

    checkpoints = validate_uap_files(cli.uap_dir, cli.iterations, cli.uap_step)
    print(f"UAP checkpoints: {checkpoints}")
    print_design(cli.iterations, cli.prior_batch)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = base.models.vgg16(pretrained=True).to(device).eval()
    extractor = base.FeatureExtractor(model)
    uap_loader = UAPCheckpointLoader(cli.uap_dir, cli.uap_step, device)

    features = []
    prior_labels = []
    difficulty_labels = []
    kl_values = []

    for iteration in range(cli.iterations):
        difficulty = difficulty_for_iteration(iteration)
        states = states_for_difficulty(difficulty, cli.prior_batch)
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

        for prior, feature_batch, kl_batch in (
            ("Gauss", feature_gauss, kl_gauss),
            ("Jigsaw", feature_jigsaw, kl_jigsaw),
            ("Perlin", feature_perlin, kl_perlin),
        ):
            features.append(feature_batch)
            kl_values.append(kl_batch)
            prior_labels.extend([prior] * feature_batch.shape[0])
            difficulty_labels.extend([difficulty] * feature_batch.shape[0])

        del gauss, jigsaw, perlin, gauss_adv, jigsaw_adv, perlin_adv
        if torch.cuda.is_available() and (iteration + 1) % 100 == 0:
            torch.cuda.empty_cache()
        if (iteration + 1) % 100 == 0 or iteration == 0:
            print(
                f"Iteration {iteration + 1}/{cli.iterations} done "
                f"(difficulty={difficulty})."
            )

    os.makedirs(cli.output_dir, exist_ok=True)
    analyze_prior_group_richness(
        features,
        prior_labels,
        difficulty_labels,
        kl_values,
        save_prefix=os.path.join(
            cli.output_dir, "explicit_prior_group_feature_richness"
        ),
    )


if __name__ == "__main__":
    main()
