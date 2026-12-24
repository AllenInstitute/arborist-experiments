"""Evaluate trained merge detectors and NEURD on the held-out sparse IT2 benchmark."""

import argparse
import json
from pathlib import Path

from neuron_proofreader.machine_learning.finetuning import detector_from_ckpt
from neuron_proofreader.merge_proofreading.merge_packs import MergePack, PackedMergeLoader
from neuron_proofreader.utils.ml_util import TensorDict, inference_autocast
import numpy as np
import pandas as pd
import torch

from arborist_experiments.baselines.morphology import neurd

from .benchmark_it2 import DIST_TO_TRACE_UM, align_neurons, benchmark_sites, evaluate_it2
from .detectors import HeuristicMergeDetector
from .experiment import BENCHMARK, DEFAULT_SUBGRAPH_RADIUS, GRAPH_BASELINES, MODALITIES
from .registry import build_learned_detector

GROUP_KEYS = ["model", "arm", "depth", "tag"]
SUMMARY_METRICS = ["roc_auc", "pr_auc", "f1", "fp", "recall", "reach_rec", "reach_f1"]


def load_neurons(packs: Path, benchmark_dir: Path | None) -> dict:
    """Return neuron memberships and annotations in the staged site order."""
    pack = json.loads((packs / f"{BENCHMARK}.json").read_text())
    if benchmark_dir is not None:
        _, _, reference_sites, metadata = benchmark_sites(benchmark_dir)
        return align_neurons(pack["sites"], reference_sites, metadata["neurons"])
    metadata = pack["metadata"]
    if "neurons" not in metadata:
        raise ValueError("Provide --benchmark-dir for an IT2 pack without neuron metadata")
    if metadata.get("overlap_radius_um") != DIST_TO_TRACE_UM:
        raise ValueError(f"Restage {BENCHMARK} with a {DIST_TO_TRACE_UM:g} µm trace cutoff")
    return metadata["neurons"]


# --- Checkpoint evaluation ---
def _load_run(path: Path, device: str) -> tuple[torch.nn.Module, dict]:
    """Read weights and validation settings together, once per run."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "run" not in ckpt:
        raise ValueError(f"{path}: expected a supervised run, not bare encoder weights")

    if ckpt["run"]["model"] in GRAPH_BASELINES:
        model = build_learned_detector(ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
    else:
        model = detector_from_ckpt(ckpt)
    del ckpt["state_dict"]
    return model.to(device).eval(), ckpt


def score_run(path: Path, packs: Path, batch_size: int, device: str, neurons: dict) -> list[dict]:
    """Score one checkpoint and attach its run settings to each operating point."""
    model, ckpt = _load_run(path, device)
    run = ckpt["run"]
    modality = MODALITIES[run["model"]]
    subgraph_radius = run["depth"]
    pack = MergePack.open(packs, BENCHMARK, modality, subgraph_radius)

    # Run inference once, then evaluate every cutoff on the same scores.
    scores = _predict_sites(model, pack, batch_size, device)
    thresholds = _val_thresholds(ckpt)
    metrics = evaluate_it2(pack.sites, neurons, scores, thresholds)

    # A vision-only checkpoint is shared across graph variants and radii.
    if modality == "image":
        run = {**run, "arm": "-", "depth": 0}
    return [dict(run, epoch=ckpt["epoch"], **result) for result in metrics]


def score_neurd(
    subgraph_radius: int, packs: Path, batch_size: int, device: str, neurons: dict
) -> list[dict]:
    """Score the fixed NEURD rules without fitting a model or a threshold on IT2."""
    model = HeuristicMergeDetector(neurd.rule_margins, neurd.WEIGHTS).to(device).eval()
    pack = MergePack.open(packs, BENCHMARK, "graph", subgraph_radius)
    scores = _predict_sites(model, pack, batch_size, device)

    # NEURD fires strictly above 0.5; IT2 counts scores inclusively.
    cutoff = np.nextafter(np.float32(0.5), np.float32(1))
    metrics = evaluate_it2(pack.sites, neurons, scores, {"rule": float(cutoff)})
    run = dict(model="neurd", seed=None, arm="-", depth=subgraph_radius, epoch=None)
    return [dict(run, **result) for result in metrics]


@torch.inference_mode()
def _predict_sites(model, pack: MergePack, batch_size: int, device: str) -> np.ndarray:
    """Predict one probability per site in pack order, without augmentation."""
    predictions = []
    for inputs, _ in PackedMergeLoader([pack], batch_size):
        with inference_autocast(device):
            logits = model(TensorDict.move(inputs, device))
        predictions.append(logits.float().sigmoid().flatten().cpu().numpy())
    scores = np.concatenate(predictions)
    if len(scores) != len(pack.sites) or not np.isfinite(scores).all():
        raise ValueError(f"{type(model).__name__}: invalid or missing candidate scores")
    return scores


def _val_thresholds(ckpt: dict) -> dict[str, float]:
    """Use only validation-calibrated cutoffs stored with the weights."""
    if "val_threshold" in ckpt:
        tag = f"val{100 * ckpt['enforced_recall']:g}"
        return {tag: ckpt["val_threshold"]}

    # Older runs stored two cutoffs at the same epoch.
    return {f"val{target}": ckpt[f"val_threshold_{target}"] for target in (95, 96)}


# --- Reporting ---
def _save_results(results: pd.DataFrame, output: Path) -> None:
    """Write individual runs and the mean and standard deviation across seeds."""
    grouped = results.groupby(GROUP_KEYS)
    summary = grouped[SUMMARY_METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["seeds"] = grouped["seed"].count()

    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "it2.csv", index=False)
    summary.to_csv(output / "summary.csv")
    print(summary.round(4).to_string())


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--runs", type=Path, help="Training output directory with completed runs")
    source.add_argument(
        "--checkpoints", dest="ckpts", nargs="+", type=Path, help="Selected best checkpoints"
    )
    parser.add_argument(
        "--neurd",
        nargs="?",
        type=int,
        const=DEFAULT_SUBGRAPH_RADIUS,
        dest="neurd_subgraph_radius",
        metavar="SUBGRAPH_RADIUS",
        help="Include NEURD at this subgraph radius in µm (default: %(const)s)",
    )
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
    if args.batch_size < 1 or (
        args.neurd_subgraph_radius is not None and args.neurd_subgraph_radius < 1
    ):
        parser.error("batch size and subgraph radius must be positive")

    # Discover only completed runs. Explicit checkpoints retain the caller's order.
    ckpt_paths = args.ckpts or []
    if args.runs is not None:
        ckpt_paths = [p.with_name("best.pth") for p in sorted(args.runs.glob("*/done.json"))]
        if not ckpt_paths:
            parser.error(f"No completed runs in {args.runs}")
    if not ckpt_paths and args.neurd_subgraph_radius is None:
        parser.error("provide --runs, --checkpoints or --neurd")

    # Share the same annotated sites and scoring protocol across detectors.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    neurons = load_neurons(args.packs, args.benchmark_dir)
    run_metrics = []
    for ckpt_path in ckpt_paths:
        run_metrics.extend(score_run(ckpt_path, args.packs, args.batch_size, device, neurons))
    if args.neurd_subgraph_radius is not None:
        run_metrics.extend(
            score_neurd(args.neurd_subgraph_radius, args.packs, args.batch_size, device, neurons)
        )
    results = pd.DataFrame(run_metrics)
    if results.duplicated(GROUP_KEYS + ["seed"]).any():
        parser.error("duplicate model/arm/depth/seed in checkpoint list")
    _save_results(results, args.output)


if __name__ == "__main__":
    main()
