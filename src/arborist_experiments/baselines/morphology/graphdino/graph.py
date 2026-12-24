"""GraphDINO graph collation and terminal-branch helpers (Weis et al., 2023)."""

import numpy as np
import torch

from ...tree_util import (
    adjacency,
    laplacian_pe,
    n_children,
    subsample,
    take_nodes,
    tree_graph,
)

__all__ = [
    "adjacency",
    "collate_graphs",
    "laplacian_pe",
    "n_children",
    "subsample",
    "take_nodes",
    "terminal_branch_nodes",
    "tree_graph",
]


def terminal_branch_nodes(parents):
    """
    Nodes on terminal branches: leaves and the unbranched paths leading up
    to them, up to but excluding the nearest branch point or the root.

    Parameters
    ----------
    parents : numpy.ndarray
        Shape (N,).

    Returns
    -------
    numpy.ndarray
        Node indices.
    """
    children = n_children(parents)
    nodes = []
    for i in np.flatnonzero(children[1:] == 0) + 1:
        while i > 0 and children[i] <= 1:
            nodes.append(i)
            i = parents[i]
    return np.asarray(nodes, dtype=np.int64)


def collate_graphs(graphs, pe_dim):
    """
    Pads a batch of graphs to the largest one and computes the positional
    encodings.

    Parameters
    ----------
    graphs : List[Tuple[numpy.ndarray, numpy.ndarray]]
        (xyz, parents) pairs, see ``tree_graph``.
    pe_dim : int
        Dimension of the positional encoding, see ``laplacian_pe``.

    Returns
    -------
    xyz : torch.Tensor
        Shape (B, N, 3).
    pe : torch.Tensor
        Shape (B, N, pe_dim).
    adj : torch.Tensor
        Shape (B, N + 1, N + 1); token 0 is the CLS token, which is its
        own only neighbor.
    pad_mask : torch.Tensor
        Shape (B, N + 1) bool, True at padded tokens.
    """
    sizes = [len(parents) for _, parents in graphs]
    B, N = len(graphs), max(sizes)
    xyz = np.zeros((B, N, 3), dtype=np.float32)
    adj = np.zeros((B, N + 1, N + 1), dtype=np.float32)
    pad_mask = np.ones((B, N + 1), dtype=bool)
    for i, (xyz_i, parents) in enumerate(graphs):
        n = sizes[i]
        xyz[i, :n] = xyz_i
        adj[i, 1 : n + 1, 1 : n + 1] = adjacency(parents)
        pad_mask[i, : n + 1] = False
    adj[:, 0, 0] = 1

    xyz, adj, pad_mask = torch.from_numpy(xyz), torch.from_numpy(adj), torch.from_numpy(pad_mask)
    if min(sizes) == N:
        pe = laplacian_pe(adj[:, 1:, 1:], pe_dim)
    else:
        # Padded nodes would add eigenvalues of their own to the spectrum
        pe = torch.zeros(B, N, pe_dim)
        for i, n in enumerate(sizes):
            pe[i, :n] = laplacian_pe(adj[i : i + 1, 1 : n + 1, 1 : n + 1], pe_dim)[0]
    return xyz, pe, adj, pad_mask
