"""Evaluate selected checkpoints on the held-out sparse IT2 benchmark."""

import argparse
import json
from pathlib import Path

from neuron_proofreader.machine_learning.finetuning import load_detector
from neuron_proofreader.merge_proofreading.merge_packs import MergePack, PackedMergeLoader
from neuron_proofreader.utils.ml_util import TensorDict, inference_autocast
import numpy as np
import pandas as pd
import torch

from .benchmark_it2 import OVERLAP_RADIUS_UM, align_neurons, benchmark_sites, evaluate_it2
from .experiment import BENCHMARK, MODALITIES

GROUP_KEYS = ["model", "arm", "depth", "tag"]
SUMMARY_METRICS = ["roc_auc", "pr_auc", "f1", "fp", "recall", "reach_rec", "reach_f1"]


def load_neurons(packs: Path, benchmark_dir: Path | None) -> dict:
    """Return neuron memberships and annotations in the staged site order."""
    index = json.loads((packs / f"{BENCHMARK}.json").read_text())
    if benchmark_dir is not None:
        _, _, reference_sites, metadata = benchmark_sites(benchmark_dir)
        return align_neurons(index["sites"], reference_sites, metadata["neurons"])
    metadata = index["metadata"]
    if "neurons" not in metadata:
        raise ValueError("Provide --benchmark-dir for an IT2 pack without neuron metadata")
    if metadata.get("overlap_radius_um") != OVERLAP_RADIUS_UM:
        raise ValueError(f"Restage {BENCHMARK} with a {OVERLAP_RADIUS_UM:g} µm overlap radius")
    return metadata["neurons"]


# --- Checkpoint evaluation ---
@torch.inference_mode()
def score_run(path: Path, packs: Path, batch_size: int, device: str, neurons: dict) -> list[dict]:
    """Score one checkpoint and attach its run settings to each operating point."""
    model, checkpoint = load_detector(path, device)
    run = checkpoint["run"]
    modality = MODALITIES[run["model"]]
    pack = MergePack.open(packs, BENCHMARK, modality, run["depth"])

    # Run inference once, then evaluate every cutoff on the same scores.
    scores = _predict_sites(model, pack, batch_size, device)
    if len(scores) != len(pack.sites) or not np.isfinite(scores).all():
        raise ValueError(f"{path}: invalid or missing candidate scores")
    thresholds = _val_thresholds(checkpoint)
    metrics = evaluate_it2(pack.sites, neurons, scores, thresholds)

    # A vision-only checkpoint is shared across graph variants and radii.
    if modality == "image":
        run = {**run, "arm": "-", "depth": 0}
    return [dict(run, epoch=checkpoint["epoch"], **result) for result in metrics]


def _predict_sites(model, pack: MergePack, batch_size: int, device: str) -> np.ndarray:
    """Predict one probability per site in pack order, without augmentation."""
    predictions = []
    for inputs, _ in PackedMergeLoader([pack], batch_size):
        with inference_autocast(device):
            logits = model(TensorDict.move(inputs, device))
        predictions.append(logits.float().sigmoid().flatten().cpu().numpy())
    return np.concatenate(predictions)


def _val_thresholds(checkpoint: dict) -> dict[str, float]:
    """Use only validation-calibrated cutoffs stored with the weights."""
    if "val_threshold" in checkpoint:
        tag = f"val{100 * checkpoint['enforced_recall']:g}"
        return {tag: checkpoint["val_threshold"]}

    # Older runs stored two cutoffs at the same epoch.
    return {f"val{target}": checkpoint[f"val_threshold_{target}"] for target in (95, 96)}


# --- Reporting ---
def _save_results(results: pd.DataFrame, output: Path) -> None:
    """Write individual runs and the mean and standard deviation across seeds."""
    grouped = results.groupby(GROUP_KEYS)
    summary = grouped[SUMMARY_METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["seeds"] = grouped.size()

    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "it2.csv", index=False)
    summary.to_csv(output / "summary.csv")
    print(summary.round(4).to_string())


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--benchmark-dir", type=Path, help="IT2 root for existing packs without neuron metadata"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for per-seed and aggregate CSVs"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    return parser


def main(argv=None):
    parser = _argument_parser()
    args = parser.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    neurons = load_neurons(args.packs, args.benchmark_dir)

    # Keep the caller's checkpoint order in the per-seed report.
    run_metrics = []
    for path in args.checkpoints:
        run_metrics.extend(score_run(path, args.packs, args.batch_size, device, neurons))
    results = pd.DataFrame(run_metrics)
    if results.duplicated(GROUP_KEYS + ["seed"]).any():
        parser.error("duplicate model/arm/depth/seed in checkpoint list")
    _save_results(results, args.output)


if __name__ == "__main__":
    main()
