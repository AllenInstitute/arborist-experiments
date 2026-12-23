"""Select sparse IT2 candidates and record annotated merges by neuron."""

import ast
from collections import defaultdict
import csv
import json
from pathlib import Path

from scipy.spatial import KDTree

DIST_TO_TRACE_UM = 10.0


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
    idx_by_node, neurons = {}, {}
    for trace in traces:
        neuron_id = trace.stem
        trace_xyz = reader.read_swc(str(trace))["xyz"]
        nodes = _candidate_nodes(graph, branches_by_swc, fragment_ids[neuron_id], trace_xyz)
        idxs = []
        for node in nodes:
            if node not in idx_by_node:
                idx_by_node[node] = len(idx_by_node)
            idxs.append(idx_by_node[node])
        neurons[neuron_id] = {"indices": idxs, "gt_xyz": ground_truth[neuron_id]}

    # Keep the graph roots and site data in exactly the same order.
    roots = list(idx_by_node)
    sites = [
        {"swc_id": graph.node_swc_id(node), "xyz": graph.node_xyz[node].tolist()} for node in roots
    ]
    metadata = {"neurons": neurons, "overlap_radius_um": DIST_TO_TRACE_UM}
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
    membership_path = directory / "neuron_to_swc_ids.json"
    if membership_path.exists():
        return json.loads(membership_path.read_text())

    fragments = {}
    for neuron_id in neuron_ids:
        swc_ids = [path.stem for path in (directory / neuron_id).glob("*.swc")]
        if not swc_ids:
            raise ValueError(f"No fragment membership for {neuron_id}; provide {membership_path}")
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
    dists, _ = KDTree(trace_xyz).query(graph.node_xyz[nodes])
    return [node for node, dist in zip(nodes, dists) if dist <= DIST_TO_TRACE_UM]
