"""Rooted-tree topology and unrolling helpers shared across baselines.

``ParentTree`` wraps a 1D ``parents`` array (``parents[0] == -1`` for the root,
every node listed after its parent), independent of whether nodes represent 3D
points or ``TreeSample`` curves.
"""

from dataclasses import dataclass

from arborist.utils import geometry
import numpy as np
import torch
import torch.nn.functional as F


def _remove_node(node: int, parents: np.ndarray, children: list[set[int]]) -> None:
    """Bypass ``node`` by reattaching any child to its parent."""
    parent = parents[node]
    children[parent].discard(node)
    for child in children[node]:
        parents[child] = parent
        children[parent].add(child)


@dataclass(frozen=True)
class ParentTree:
    """Rooted tree stored as a parent-pointer array in parent-first order."""

    parents: np.ndarray

    def __post_init__(self) -> None:
        parents = np.asarray(self.parents, dtype=np.int64)
        if not len(parents) or parents[0] != -1:
            raise ValueError("ParentTree must be non-empty with parents[0] == -1")
        object.__setattr__(self, "parents", parents)

    def __len__(self) -> int:
        return len(self.parents)

    def n_children(self) -> np.ndarray:
        """Return the number of children of each node."""
        return np.bincount(self.parents[1:], minlength=len(self.parents))

    def children(self) -> list[list[int]]:
        """Return per-node child index lists."""
        children = [[] for _ in range(len(self))]
        for i in range(1, len(self)):
            children[self.parents[i]].append(i)
        return children

    def leaves(self) -> np.ndarray:
        """Return sorted indices of non-root nodes with no children."""
        return np.flatnonzero(self.n_children()[1:] == 0) + 1

    def undirected_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(src, dst)`` containing both directions of every edge."""
        children = np.arange(1, len(self))
        return np.concatenate((children, self.parents[1:])), np.concatenate(
            (self.parents[1:], children)
        )

    def adjacency(self) -> np.ndarray:
        """Return a symmetric ``(N, N)`` float32 adjacency matrix with self-loops when N > 1."""
        n = len(self)
        adj = np.zeros((n, n), dtype=np.float32)
        src, dst = self.undirected_edges()
        adj[src, dst] = 1
        if n > 1:
            adj[np.arange(n), np.arange(n)] = 1
        return adj

    def subset(self, keep: np.ndarray) -> "ParentTree":
        """Restrict the tree to boolean mask ``keep`` (must include root and kept parents)."""
        new_idxs = np.cumsum(keep) - 1
        new_parents = new_idxs[self.parents[keep][1:]]
        return ParentTree(np.concatenate(([-1], new_parents)).astype(np.int64))

    def subsample(self, n_nodes: int, rng) -> tuple["ParentTree", np.ndarray]:
        """Drop random non-branch nodes down to ``n_nodes``, returning ``(tree, keep)``."""
        keep = np.ones(len(self), dtype=bool)
        n_remove = len(self) - n_nodes
        if n_remove <= 0:
            return self, keep

        parents = self.parents.copy()
        children = [set(cs) for cs in self.children()]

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
        return ParentTree(parents).subset(keep), keep


def curve_xyz(curve, start=None):
    """Reconstruct (N, 3) coordinates from a leading-zero difference curve."""
    pts = geometry.reconstruct_diffs(curve[1:])
    return pts if start is None else start + pts


def tree_graph(tree_sample) -> tuple[np.ndarray, ParentTree]:
    """Unroll the curves of a TreeSample into ``(xyz, ParentTree)`` in microns."""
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
    return np.concatenate(xyz).astype(np.float32), ParentTree(parents)


def subsample(
    xyz: np.ndarray, tree: ParentTree, n_nodes: int, rng
) -> tuple[np.ndarray, ParentTree]:
    """Subsample ``tree`` to ``n_nodes`` and slice ``xyz`` to match."""
    sub_tree, keep = tree.subsample(n_nodes, rng)
    return xyz[keep], sub_tree


def sample_trees(tree_samples, max_nodes: int, rng=None) -> list[tuple[np.ndarray, ParentTree]]:
    """Unroll and subsample TreeSamples into ``(xyz, ParentTree)`` pairs.

    When ``rng`` is None, each tree uses a fixed seed so evaluation does not
    depend on batch order.
    """
    graphs = []
    for tree_sample in tree_samples:
        sample_rng = rng if rng is not None else np.random.default_rng(0)
        graphs.append(subsample(*tree_graph(tree_sample), max_nodes, sample_rng))
    return graphs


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
