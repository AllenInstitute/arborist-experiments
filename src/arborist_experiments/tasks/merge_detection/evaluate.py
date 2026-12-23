"""Evaluate explicit best checkpoints on the held-out sparse IT2 benchmark."""

import argparse
import json
from pathlib import Path

from neuron_proofreader.machine_learning.finetuning import load_detector
from neuron_proofreader.merge_proofreading.merge_packs import MergePack, PackedMergeLoader
from neuron_proofreader.utils.ml_util import TensorDict, inference_autocast
import numpy as np
import pandas as pd
import torch

from .benchmark_it2 import align_neurons, benchmark_sites, evaluate_it2
from .experiment import BENCHMARK, MODALITIES


def load_neurons(packs: Path, benchmark_dir: Path | None) -> dict:
    """Recover per-neuron ground truth for packs staged without an evaluation index."""
    index = json.loads((packs / f"{BENCHMARK}.json").read_text())
    if benchmark_dir is not None:
        _, _, sites, metadata = benchmark_sites(benchmark_dir)
        return align_neurons(index["sites"], sites, metadata["neurons"])
    if "neurons" not in index["metadata"]:
        raise ValueError("Provide --benchmark-dir for an IT2 pack without neuron metadata")
    return index["metadata"]["neurons"]


@torch.inference_mode()
def score_run(path: Path, packs: Path, batch_size: int, device: str, neurons: dict) -> list[dict]:
    """Score in pack order, without the training sampler or augmentations."""
    model, checkpoint = load_detector(path, device)
    run = checkpoint["run"]
    pack = MergePack.open(packs, BENCHMARK, MODALITIES[run["model"]], run["depth"])
    predictions = []
    for inputs, _ in PackedMergeLoader([pack], batch_size):
        with inference_autocast(device):
            logits = model(TensorDict.move(inputs, device))
        predictions.append(logits.float().sigmoid().flatten().cpu().numpy())
    scores = np.concatenate(predictions)
    if len(scores) != len(pack.sites) or not np.isfinite(scores).all():
        raise ValueError(f"{path}: invalid or missing candidate scores")

    if "val_threshold" in checkpoint:
        tag = f"val{100 * checkpoint['enforced_recall']:g}"
        thresholds = {tag: checkpoint["val_threshold"]}
    else:
        # Older runs stored both cutoffs at the same validation epoch.
        thresholds = {f"val{k}": checkpoint[f"val_threshold_{k}"] for k in (95, 96)}
    rows = evaluate_it2(pack.sites, neurons, scores, thresholds)
    if run["model"] not in ("multimodal", "arborist"):
        run = {**run, "arm": "-", "depth": 0}
    return [dict(run, epoch=checkpoint["epoch"], **row) for row in rows]


def main(argv=None):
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
    args = parser.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    neurons = load_neurons(args.packs, args.benchmark_dir)
    rows = []
    for path in args.checkpoints:
        rows.extend(score_run(path, args.packs, args.batch_size, device, neurons))
    results = pd.DataFrame(rows)
    keys = ["model", "arm", "depth", "tag"]
    if results.duplicated(keys + ["seed"]).any():
        parser.error("duplicate model/arm/depth/seed in checkpoint list")
    metrics = ["roc_auc", "pr_auc", "f1", "fp", "recall", "reach_rec", "reach_f1"]
    summary = results.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["seeds"] = results.groupby(keys).size()
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "it2.csv", index=False)
    summary.to_csv(args.output / "summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
