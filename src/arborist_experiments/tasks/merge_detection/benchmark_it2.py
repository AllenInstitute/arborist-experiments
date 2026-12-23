"""Sparse IT2: score a shared fragment once, but match detections per neuron."""

import ast
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree
from sklearn.metrics import average_precision_score, roc_auc_score

MATCH_UM = 25.0
NMS_UM = 8.0


def _ground_truth(path: Path) -> dict:
    sites = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            neuron = row.get("neuron_id") or row["cell_id"]
            xyz = ast.literal_eval(row.get("xyz") or row["xyz_um"])
            sites[neuron].append(list(map(float, xyz)))
    return sites


def _fragment_ids(directory: Path, neurons: list[str]) -> dict:
    index = directory / "neuron_to_swc_ids.json"
    if index.exists():
        return json.loads(index.read_text())
    result = {}
    for neuron in neurons:
        ids = [p.stem for p in (directory / neuron).glob("*.swc")]
        if not ids:
            raise ValueError(f"No fragment membership for {neuron}; provide {index}")
        result[neuron] = ids
    return result


def benchmark_sites(directory: Path):
    """Select sparse branch points within 15 µm of each neuron's tracing."""
    from arborist.utils.swc_loading import Reader
    from neuron_proofreader.fragments_graph import FragmentsGraph

    fragments = directory / "data/pred_swcs"
    traces = sorted((directory / "data/gt_swcs").glob("*.swc"))
    memberships = _fragment_ids(fragments, [p.stem for p in traces])
    gt = _ground_truth(directory / "solution.csv")
    if not traces or set(gt) - {p.stem for p in traces}:
        raise ValueError("Missing GT tracings or inconsistent neuron IDs")

    # Branch degree and rooted trees are local to one connected fragment.
    graph = FragmentsGraph(
        anisotropy=(0.748, 0.748, 1.0),
        use_anisotropy=False,
        min_cable_length=50,
        node_spacing=5,
        prune_depth=20,
    )
    graph.load(str(fragments / "unique_swcs.zip"))
    by_swc = defaultdict(list)
    for node in graph.branching_nodes():
        by_swc[graph.node_swc_id(node)].append(int(node))

    # Stable SWC order also breaks equal-score ties for spatial suppression.
    reader = Reader(verbose=False)
    indices, neurons = {}, {}
    for trace in traces:
        neuron = trace.stem
        xyz = reader.parse(trace.read_text().splitlines(), trace.name)["xyz"]
        nodes = [
            n
            for sid in sorted(memberships[neuron])
            for n in by_swc[sid if "." in sid else f"{sid}.0"]
        ]
        if len(xyz) and nodes:
            distances = KDTree(xyz).query(graph.node_xyz[nodes])[0]
            nodes = [n for n, d in zip(nodes, distances) if d <= 15.0]
        rows = [indices.setdefault(n, len(indices)) for n in nodes]
        neurons[neuron] = {"indices": rows, "gt_xyz": gt[neuron]}
    sites = [{"swc_id": graph.node_swc_id(n), "xyz": graph.node_xyz[n].tolist()} for n in indices]
    return graph, list(indices), sites, {"neurons": neurons}


def align_neurons(sites: list[dict], reference: list[dict], neurons: dict) -> dict:
    """Match an existing unordered IT2 pack to the local benchmark by SWC and XYZ."""

    def key(site):
        return site["swc_id"], tuple(round(float(v), 2) for v in site["xyz"])

    rows = {key(site): i for i, site in enumerate(sites)}
    keys = [key(site) for site in reference]
    if len(rows) != len(sites) or len(keys) != len(rows) or set(keys) != rows.keys():
        raise ValueError("IT2 candidates differ from the pack; restage the benchmark")
    return {
        name: {"gt_xyz": data["gt_xyz"], "indices": [rows[keys[i]] for i in data["indices"]]}
        for name, data in neurons.items()
    }


@dataclass
class Neuron:
    """Per-neuron AUC rows and post-NMS score cutoffs for GT and false alarms."""

    labels: np.ndarray
    scores: np.ndarray
    gt_scores: np.ndarray
    false_scores: np.ndarray
    reachable: int

    @classmethod
    def score(cls, xyz, scores, gt) -> "Neuron":
        # Match in both directions: redundant hits are not additional TPs or FPs.
        gt = np.asarray(gt, dtype=float).reshape(-1, 3)
        tree = KDTree(xyz)
        neighbors = tree.query_ball_point(gt, MATCH_UM)
        labels = np.zeros(len(xyz), dtype=bool)
        for group in neighbors:
            labels[group] = True

        # Higher scores suppress lower scores, so a single pass works for all thresholds.
        suppressed = np.zeros(len(xyz), dtype=bool)
        kept = np.zeros(len(xyz), dtype=bool)
        near = tree.query_ball_tree(tree, NMS_UM)
        for i in np.argsort(-scores, kind="stable"):
            if not suppressed[i]:
                suppressed[near[i]] = True
                kept[i] = True
        kept_scores = np.where(kept, scores, -np.inf)
        gt_scores = np.array([kept_scores[g].max(initial=-np.inf) for g in neighbors])
        return cls(
            labels, scores, gt_scores, scores[kept & ~labels], sum(bool(g) for g in neighbors)
        )


def evaluate_it2(
    sites: list[dict], neurons: dict, scores: np.ndarray, thresholds: dict
) -> list[dict]:
    """Compute per-site AUCs and micro-averaged, spatially matched operating points."""
    xyz = np.asarray([s["xyz"] for s in sites], dtype=float)
    results = []
    for neuron in neurons.values():
        rows = neuron["indices"]
        if any(i < 0 or i >= len(sites) for i in rows):
            raise ValueError("IT2 neuron references an invalid patch index")
        results.append(Neuron.score(xyz[rows], scores[rows], neuron["gt_xyz"]))
    labels = np.concatenate([r.labels for r in results])
    values = np.concatenate([r.scores for r in results])
    gt = np.concatenate([r.gt_scores for r in results])
    false = np.concatenate([r.false_scores for r in results])
    reachable = sum(r.reachable for r in results)
    if not reachable or labels.all():
        raise ValueError("IT2 evaluation needs both positive and negative candidate rows")
    metrics = dict(
        n_neurons=len(neurons),
        n_unique_sites=len(sites),
        n_gt=len(gt),
        n_reach=reachable,
        roc_auc=roc_auc_score(labels, values),
        pr_auc=average_precision_score(labels, values),
    )

    # These are descriptive test-set operating points, not validation thresholds.
    cuts = dict(thresholds)
    for target in (95, 96):
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = (lo + hi) / 2
            if np.count_nonzero(gt >= mid) / reachable >= target / 100:
                lo = mid
            else:
                hi = mid
        cuts[f"reach{target}"] = lo
    return [
        dict(metrics, tag=tag, thr=t, **counts(gt, false, reachable, t)) for tag, t in cuts.items()
    ]


def counts(gt, false, reachable, threshold):
    """Report both ordinary recall and recall relative to reachable merges."""
    tp = int(np.count_nonzero(gt >= threshold))
    fp = int(np.count_nonzero(false >= threshold))
    precision = tp / max(tp + fp, 1)
    return dict(
        tp=tp,
        fp=fp,
        fn=len(gt) - tp,
        precision=precision,
        recall=tp / len(gt),
        reach_rec=tp / reachable,
        f1=2 * tp / (tp + fp + len(gt)),
        reach_f1=2 * tp / (tp + fp + reachable),
    )
