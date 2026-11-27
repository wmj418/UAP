#!/usr/bin/env python3
"""Convert LoRA-HPSR JSONL diagnostics to CSV and analysis plots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def load_records(path):
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return records


def flatten_record(value, prefix=""):
    flattened = {}
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(flatten_record(child, child_prefix))
    elif isinstance(value, (list, tuple)):
        flattened[prefix] = json.dumps(value, ensure_ascii=False)
    else:
        flattened[prefix] = value
    return flattened


def write_csv(path, records):
    rows = [flatten_record(record) for record in records]
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_line_plot(path, x_values, series, title, ylabel, horizontal_zero=False):
    if not x_values or not series:
        return
    plt.figure(figsize=(9, 5))
    for label, values in series.items():
        plt.plot(x_values, values, label=label, linewidth=1.5)
    if horizontal_zero:
        plt.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def create_plots(output_dir, iteration_records, fr_records):
    if iteration_records:
        iterations = [record["iteration"] for record in iteration_records]
        cosine_keys = sorted(
            iteration_records[0]["gradient_diversity"]["pairwise_cosine"].keys()
        )
        save_line_plot(
            output_dir / "gradient_pairwise_cosine.png",
            iterations,
            {
                key: [
                    record["gradient_diversity"]["pairwise_cosine"][key]
                    for record in iteration_records
                ]
                for key in cosine_keys
            },
            "Pairwise UAP-gradient Cosine Similarity",
            "Cosine similarity",
            horizontal_zero=True,
        )
        save_line_plot(
            output_dir / "gradient_ensemble_health.png",
            iterations,
            {
                "cancellation_ratio": [
                    record["gradient_diversity"]["cancellation_ratio"]
                    for record in iteration_records
                ],
                "temporal_cosine": [
                    record["final_gradient"]["temporal_cosine"]
                    if record["final_gradient"]["temporal_cosine"] is not None
                    else float("nan")
                    for record in iteration_records
                ],
            },
            "Ensemble Gradient Health",
            "Ratio / cosine",
            horizontal_zero=True,
        )
        save_line_plot(
            output_dir / "sharpness_and_uap.png",
            iterations,
            {
                "relative_sharpness_gap": [
                    record["ensemble"]["relative_gap"] for record in iteration_records
                ],
                "uap_saturation_rate": [
                    record["uap"]["saturation_rate"] for record in iteration_records
                ],
                "loss_lt_near_fraction": [
                    record["loss_branch_fractions"]["loss_lt_near"]
                    for record in iteration_records
                ],
            },
            "Sharpness Branch and UAP Saturation",
            "Value",
        )

        model_names = list(iteration_records[0]["models"].keys())
        prior_names = ("gauss", "jigsaw", "perlin")
        fig, axes = plt.subplots(len(model_names), 1, figsize=(9, 3.2 * len(model_names)))
        if len(model_names) == 1:
            axes = [axes]
        for axis, model_name in zip(axes, model_names):
            for prior_name in prior_names:
                axis.plot(
                    iterations,
                    [
                        record["models"][model_name]["weights"][prior_name]
                        for record in iteration_records
                    ],
                    label=prior_name,
                )
            axis.set_title(model_name)
            axis.set_ylabel("Prior weight")
            axis.set_ylim(-0.02, 1.02)
            axis.grid(alpha=0.3)
            axis.legend()
        axes[-1].set_xlabel("Iteration")
        fig.suptitle("Per-model Prior Weights")
        fig.tight_layout()
        fig.savefig(output_dir / "prior_weights.png", dpi=220)
        plt.close(fig)

    if fr_records:
        iterations = [record["iteration"] for record in fr_records]
        model_names = sorted(fr_records[0]["rates"].keys())
        save_line_plot(
            output_dir / "interim_model_fooling_rates.png",
            iterations,
            {
                model_name: [record["rates"][model_name] for record in fr_records]
                for model_name in model_names
            },
            "Interim Fooling Rate of Ensemble Members",
            "Fooling rate",
        )


def main():
    args = parse_args()
    source = args.jsonl.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else source.parent / f"{source.stem}_analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(source)
    iteration_records = [record for record in records if record.get("event") == "iteration"]
    fr_records = [record for record in records if record.get("event") == "fooling_rate"]
    startup = next((record for record in records if record.get("event") == "startup"), None)
    summary = next(
        (record for record in reversed(records) if record.get("event") == "summary"), None
    )
    final_transfer = next(
        (
            record
            for record in reversed(records)
            if record.get("event") == "final_transfer_fooling_rate"
        ),
        None,
    )

    write_csv(output_dir / "iterations.csv", iteration_records)
    write_csv(output_dir / "fooling_rates.csv", fr_records)
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source": str(source),
                "startup": startup,
                "summary": summary,
                "final_transfer_fooling_rate": final_transfer,
                "iteration_record_count": len(iteration_records),
                "fooling_rate_record_count": len(fr_records),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    create_plots(output_dir, iteration_records, fr_records)
    print(f"analysis written to: {output_dir}")


if __name__ == "__main__":
    main()
