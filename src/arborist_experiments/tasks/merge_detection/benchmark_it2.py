"""Sparse IT2: score each candidate once, then match detections per neuron."""

import ast
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree
from sklearn.metrics import average_precision_score, roc_auc_score

OVERLAP_RADIUS_UM = 10.0
ANNOTATION_MATCH_RADIUS_UM = 25.0
NMS_RADIUS_UM = 8.0


# --- Candidate selection ---
def benchmark_sites(directory: Path):
    """Index unique branch points and record which sites belong to each neuron."""
    from arborist.utils.swc_loading import Reader

    # Join the predicted fragments, reference tracings and annotated merges by neuron ID.
    fragments_dir = directory / "data/pred_swcs"
    traces = sorted((directory / "data/gt_swcs").glob("*.swc"))
    neuron_ids = [trace.stem for trace in traces]
    fragment_ids = _load_fragment_ids(fragments_dir, neuron_ids)
    ground_truth = _load_ground_truth(directory / "solution.csv")
    if not traces or set(ground_truth) - set(neuron_ids):
        raise ValueError("Missing GT tracings or inconsistent neuron IDs")

    # A shared branch point gets one pack index, even when several neurons use it.
    graph, branches_by_swc = _load_branch_points(fragments_dir / "unique_swcs.zip")
    reader = Reader(verbose=False)
    index_by_node, neurons = {}, {}
    for trace in traces:
        neuron_id = trace.stem
        trace_xyz = reader.read_swc(str(trace))["xyz"]
        nodes = _candidate_nodes(graph, branches_by_swc, fragment_ids[neuron_id], trace_xyz)
        indices = []
        for node in nodes:
            if node not in index_by_node:
                index_by_node[node] = len(index_by_node)
            indices.append(index_by_node[node])
        neurons[neuron_id] = {"indices": indices, "gt_xyz": ground_truth[neuron_id]}

    # Keep the graph roots and site data in exactly the same order.
    roots = list(index_by_node)
    sites = [
        {"swc_id": graph.node_swc_id(node), "xyz": graph.node_xyz[node].tolist()} for node in roots
    ]
    metadata = {"neurons": neurons, "overlap_radius_um": OVERLAP_RADIUS_UM}
    return graph, roots, sites, metadata


def _load_ground_truth(path: Path) -> dict:
    """Read annotated merge coordinates from either supported CSV layout."""
    ground_truth = defaultdict(list)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            neuron_id = row.get("neuron_id") or row["cell_id"]
            xyz = ast.literal_eval(row.get("xyz") or row["xyz_um"])
            ground_truth[neuron_id].append(list(map(float, xyz)))
    return ground_truth


def _load_fragment_ids(directory: Path, neuron_ids: list[str]) -> dict:
    """Read the membership index or recover it from per-neuron SWC directories."""
    index = directory / "neuron_to_swc_ids.json"
    if index.exists():
        return json.loads(index.read_text())

    fragments = {}
    for neuron_id in neuron_ids:
        swc_ids = [path.stem for path in (directory / neuron_id).glob("*.swc")]
        if not swc_ids:
            raise ValueError(f"No fragment membership for {neuron_id}; provide {index}")
        fragments[neuron_id] = swc_ids
    return fragments


def _load_branch_points(path: Path):
    """Load all fragments once and group their branch points by SWC ID."""
    from neuron_proofreader.fragments_graph import FragmentsGraph

    graph = FragmentsGraph(
        anisotropy=(0.748, 0.748, 1.0),
        use_anisotropy=False,
        min_cable_length=50,
        node_spacing=5,
        prune_depth=20,
    )
    graph.load(str(path))
    branches_by_swc = defaultdict(list)
    for node in graph.branching_nodes():
        branches_by_swc[graph.node_swc_id(node)].append(int(node))
    return graph, branches_by_swc


def _candidate_nodes(graph, branches_by_swc: dict, fragment_ids: list[str], trace_xyz) -> list[int]:
    """Select branch points near a tracing, preserving tie order for suppression."""
    nodes = []
    for swc_id in sorted(fragment_ids):
        if "." not in swc_id:
            swc_id = f"{swc_id}.0"
        nodes.extend(branches_by_swc[swc_id])

    if not nodes or not len(trace_xyz):
        return []
    distances, _ = KDTree(trace_xyz).query(graph.node_xyz[nodes])
    return [node for node, distance in zip(nodes, distances) if distance <= OVERLAP_RADIUS_UM]


def align_neurons(sites: list[dict], reference: list[dict], neurons: dict) -> dict:
    """Map reference indices to the pack by fragment and rounded position."""

    def site_key(site):
        return site["swc_id"], tuple(round(float(coord), 2) for coord in site["xyz"])

    # Require a one-to-one match before reordering any neuron.
    pack_index = {site_key(site): i for i, site in enumerate(sites)}
    reference_keys = [site_key(site) for site in reference]
    if (
        len(pack_index) != len(sites)
        or len(reference) != len(sites)
        or set(reference_keys) != pack_index.keys()
    ):
        raise ValueError("IT2 candidates differ from the pack; restage the benchmark")

    reference_to_pack = [pack_index[key] for key in reference_keys]
    aligned = {}
    for neuron_id, neuron in neurons.items():
        indices = [reference_to_pack[i] for i in neuron["indices"]]
        aligned[neuron_id] = {"gt_xyz": neuron["gt_xyz"], "indices": indices}
    return aligned


# --- Per-neuron spatial matching ---
@dataclass
class Neuron:
    """All candidates for ranking, plus post-suppression scores for counting."""

    labels: np.ndarray
    scores: np.ndarray
    gt_scores: np.ndarray
    false_scores: np.ndarray
    reachable: int

    @classmethod
    def score(cls, xyz, scores, gt) -> "Neuron":
        """Label candidates before suppression and count each annotation at most once."""
        # A candidate is positive for AUC if it is close to any annotated merge.
        site_tree = KDTree(xyz)
        gt_xyz = np.asarray(gt, dtype=float).reshape(-1, 3)
        matches = site_tree.query_ball_point(gt_xyz, ANNOTATION_MATCH_RADIUS_UM)
        labels = np.zeros(len(xyz), dtype=bool)
        for indices in matches:
            labels[indices] = True

        # Reachability is measured before suppression. Only surviving scores count as hits.
        kept = _non_max_suppression(site_tree, scores)
        kept_scores = np.where(kept, scores, -np.inf)
        return cls(
            labels=labels,
            scores=scores,
            gt_scores=np.array([kept_scores[indices].max(initial=-np.inf) for indices in matches]),
            false_scores=scores[kept & ~labels],
            reachable=sum(bool(indices) for indices in matches),
        )


def _non_max_suppression(site_tree: KDTree, scores: np.ndarray) -> np.ndarray:
    """Keep the highest score in each neighborhood, breaking ties by site order."""
    neighbors = site_tree.query_ball_tree(site_tree, NMS_RADIUS_UM)
    suppressed = np.zeros(len(scores), dtype=bool)
    kept = np.zeros(len(scores), dtype=bool)
    for index in np.argsort(-scores, kind="stable"):
        if suppressed[index]:
            continue
        kept[index] = True
        suppressed[neighbors[index]] = True
    return kept


# --- Benchmark metrics ---
def evaluate_it2(
    sites: list[dict], neurons: dict, scores: np.ndarray, thresholds: dict
) -> list[dict]:
    """Score candidates per neuron and pool detections across the benchmark."""
    # Expand shared sites back to their per-neuron memberships.
    xyz = np.asarray([site["xyz"] for site in sites], dtype=float)
    results = []
    for neuron in neurons.values():
        indices = neuron["indices"]
        if any(i < 0 or i >= len(sites) for i in indices):
            raise ValueError("IT2 neuron references an invalid patch index")
        results.append(Neuron.score(xyz[indices], scores[indices], neuron["gt_xyz"]))

    # Rank all candidates, but count only spatially distinct detections.
    gt_scores = np.concatenate([result.gt_scores for result in results])
    false_scores = np.concatenate([result.false_scores for result in results])
    reachable = sum(result.reachable for result in results)
    metrics = dict(
        n_neurons=len(neurons),
        n_unique_sites=len(sites),
        n_gt=len(gt_scores),
        n_reach=reachable,
        **_ranking_metrics(results),
    )

    # Reach-matched cutoffs are retrospective comparisons, not validation thresholds.
    cutoffs = dict(thresholds)
    for target in (95, 96):
        cutoffs[f"reach{target}"] = _reach_threshold(gt_scores, reachable, target / 100)

    threshold_metrics = []
    for tag, threshold in cutoffs.items():
        detections = counts(gt_scores, false_scores, reachable, threshold)
        threshold_metrics.append(dict(metrics, tag=tag, thr=threshold, **detections))
    return threshold_metrics


def _ranking_metrics(results: list[Neuron]) -> dict:
    """Compute AUCs once, independent of the reported operating points."""
    labels = np.concatenate([result.labels for result in results])
    scores = np.concatenate([result.scores for result in results])
    if not labels.any() or labels.all():
        raise ValueError("IT2 evaluation needs both positive and negative candidate rows")
    return dict(
        roc_auc=roc_auc_score(labels, scores),
        pr_auc=average_precision_score(labels, scores),
    )


def _reach_threshold(gt_scores: np.ndarray, reachable: int, target: float) -> float:
    """Use the benchmark's ten-step search for the highest cutoff meeting target recall."""
    low, high = 0.0, 1.0
    for _ in range(10):
        cutoff = (low + high) / 2
        recall = np.count_nonzero(gt_scores >= cutoff) / reachable
        if recall >= target:
            low = cutoff
        else:
            high = cutoff
    return low


def counts(
    gt_scores: np.ndarray, false_scores: np.ndarray, reachable: int, threshold: float
) -> dict:
    """Report recall and F1 against both all merges and reachable merges."""
    n_gt = len(gt_scores)
    tp = int(np.count_nonzero(gt_scores >= threshold))
    fp = int(np.count_nonzero(false_scores >= threshold))
    return dict(
        tp=tp,
        fp=fp,
        fn=n_gt - tp,
        precision=tp / max(tp + fp, 1),
        recall=tp / n_gt,
        reach_rec=tp / reachable,
        f1=2 * tp / (tp + fp + n_gt),
        reach_f1=2 * tp / (tp + fp + reachable),
    )
