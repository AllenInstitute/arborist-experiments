"""Node-level rooted tree representations shared across morphology and graph baselines.

A graph is a pair ``(xyz, parents)`` with the root at index 0 and every node
listed after its parent (``parents[0] == -1``).
"""

from arborist.utils import geometry
import numpy as np
import torch
import torch.nn.functional as F


def curve_xyz(curve, start=None):
    """Reconstruct (N, 3) coordinates from a leading-zero difference curve."""
    pts = geometry.reconstruct_diffs(curve[1:])
    return pts if start is None else start + pts


def tree_graph(tree_sample):
    """Unroll the curves of a TreeSample into ``(xyz, parents)`` in microns.

    Returns ``xyz`` of shape ``(N, 3)`` float32 (root at the origin) and
    ``parents`` of shape ``(N,)`` int64 (``-1`` for the root).
    """
    xyz = [np.zeros((1, 3))]
    parents = [-1]
    distal = [0]
    n = 1
    for i, curve in enumerate(tree_sample.curves, start=1):
        anchor = distal[max(int(tree_sample.parents[i]), 0)]
        pts = curve_xyz(curve, tree_sample.positions.prox_xyz[i])[1:]
        if len(pts):
            xyz.append(pts)
            parents.extend([anchor, *range(n, n + len(pts) - 1)])
            n += len(pts)
            anchor = n - 1
        distal.append(anchor)
    return np.concatenate(xyz).astype(np.float32), np.asarray(parents, dtype=np.int64)


def n_children(parents):
    """Return the number of children of each node."""
    return np.bincount(parents[1:], minlength=len(parents))


def children_from_parents(parents):
    """Build per-node child index lists from a parent array."""
    children = [[] for _ in range(len(parents))]
    for i in range(1, len(parents)):
        children[parents[i]].append(i)
    return children


def undirected_edges(parents):
    """Return ``(src, dst)`` containing both directions of every tree edge."""
    children = np.arange(1, len(parents))
    return np.concatenate((children, parents[1:])), np.concatenate((parents[1:], children))


def take_nodes(xyz, parents, keep):
    """Restrict a graph to the boolean mask ``keep``.

    ``keep`` must include the root and the parent of every kept node.
    """
    new_idxs = np.cumsum(keep) - 1
    new_parents = new_idxs[parents[keep][1:]]
    return xyz[keep], np.concatenate(([-1], new_parents)).astype(np.int64)


def _remove_node(node, parents, children):
    """Bypass ``node`` by reattaching any child to its parent."""
    parent = parents[node]
    children[parent].discard(node)
    for child in children[node]:
        parents[child] = parent
        children[parent].add(child)


def subsample(xyz, parents, n_nodes, rng):
    """Reduce a graph to ``n_nodes`` by dropping random non-branch nodes.

    Leaves may be dropped, and removing a degree-2 node connects its parent
    and child. The root is always kept; smaller graphs are returned unchanged.
    """
    n_remove = len(parents) - n_nodes
    if n_remove <= 0:
        return xyz, parents

    parents = parents.copy()
    children = [set(cs) for cs in children_from_parents(parents)]
    keep = np.ones(len(parents), dtype=bool)

    # Removing a node can make its parent removable, so revisit in a fresh order.
    while n_remove > 0:
        for i in rng.permutation(np.flatnonzero(keep)[1:]):
            if len(children[i]) > 1:
                continue
            _remove_node(i, parents, children)
            keep[i] = False
            n_remove -= 1
            if n_remove == 0:
                break
    return take_nodes(xyz, parents, keep)


def sample_trees(tree_samples, max_nodes, rng=None):
    """Unroll and subsample TreeSamples into ``(xyz, parents)`` pairs.

    When ``rng`` is None, each tree uses a fixed seed so evaluation does not
    depend on batch order.
    """
    graphs = []
    for tree_sample in tree_samples:
        sample_rng = rng if rng is not None else np.random.default_rng(0)
        graphs.append(subsample(*tree_graph(tree_sample), max_nodes, sample_rng))
    return graphs


def adjacency(parents):
    """Return a symmetric ``(N, N)`` float32 adjacency matrix with self-loops."""
    n = len(parents)
    adj = np.zeros((n, n), dtype=np.float32)
    src, dst = undirected_edges(parents)
    adj[src, dst] = 1
    if n > 1:
        adj[np.arange(n), np.arange(n)] = 1
    return adj


def laplacian_pe(adj, pe_dim):
    """Compute normalized Laplacian eigenvectors ordered by decreasing eigenvalue.

    Skips the largest-eigenvalue eigenvector (matching ``ssl_neuron``) and
    zero-pads when a graph has fewer than ``pe_dim + 1`` nodes.
    """
    deg_inv_sqrt = adj.sum(dim=-1).clamp(min=1) ** -0.5
    eye = torch.eye(adj.shape[-1], device=adj.device)
    lap = eye - deg_inv_sqrt[:, :, None] * adj * deg_inv_sqrt[:, None, :]
    _, vecs = torch.linalg.eigh(lap)
    pe = vecs.flip(-1)[:, :, 1 : pe_dim + 1]
    return F.pad(pe, (0, pe_dim - pe.shape[-1]))
