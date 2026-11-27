"""Runnable entry point with comprehensive feature-diversity reporting."""

import copy
import os

import numpy as np
import torch

import feature_coverage_revised as base
from comprehensive_feature_coverage import analyze_comprehensive_coverage


OUTPUT_DIR = "/mnt/experiment_data/tanzhi/UAP_DATA"
UAP_PATH = (
    "/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_HPSR/Final_UAP/"
    "VGG16/TRM_UAP_HPSR_vgg16_dataset=imagenet_p_rate=0.8_n_rate=0.7_"
    "seed=123_lambda=1.0_prior=hybrid.npy"
)
N_ITERATIONS = 1000


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = base.SimpleNamespace(
        prior_batch=1,
        std=10,
        fre=1,
        gauss_t0=400,
        gauss_gamma=10,
    )

    model = base.models.vgg16(pretrained=True).to(device).eval()
    extractor = base.FeatureExtractor(model)

    uap = np.load(UAP_PATH).astype(np.float32)
    if uap.ndim == 4:
        uap = uap[0]
    uap = torch.from_numpy(uap).unsqueeze(0).to(device)

    features, labels, kl_values = [], [], []
    for iteration in range(N_ITERATIONS):
        args_gauss = base.curriculum_strategy_gauss(iteration, copy.deepcopy(args))
        args_jigsaw = base.curriculum_strategy_jigsaw(iteration, copy.deepcopy(args))
        args_perlin = base.curriculum_strategy_perlin(iteration, copy.deepcopy(args))

        gauss = base.get_gauss_prior_with_tools(args_gauss).to(device)
        jigsaw = base.get_jigsaw_prior_with_tools(args_jigsaw).to(device)
        perlin = base.get_perlin_prior_with_tools(args_perlin).to(device)

        gauss_adv = torch.clamp(gauss + uap, -127.5, 127.5)
        jigsaw_adv = torch.clamp(jigsaw + uap, -127.5, 127.5)
        perlin_adv = torch.clamp(perlin + uap, -127.5, 127.5)

        with torch.no_grad():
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (iteration + 1) % 100 == 0 or iteration == 0:
            print(f"Iteration {iteration + 1}/{N_ITERATIONS} done.")

    base.plot_tsne_by_kl(
        features,
        labels,
        kl_values,
        save_prefix=os.path.join(OUTPUT_DIR, "feature_tsne"),
    )
    analyze_comprehensive_coverage(
        features,
        labels,
        kl_values,
        save_prefix=os.path.join(OUTPUT_DIR, "feature_coverage_comprehensive"),
    )


if __name__ == "__main__":
    main()
