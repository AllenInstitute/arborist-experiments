"""
Created on Thu December 3 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Node-level view of an arborist TreeSample for GraphDINO (Weis et al., 2023,
TMLR), which works on spatially-embedded graphs with one xyz per node rather
than on curves. A graph is a pair (xyz, parents) with the root at index 0
and every node listed after its parent. The graph operations follow the
authors' code (github.com/marissaweis/ssl_neuron).
"""

import numpy as np
import torch
import torch.nn.functional as F


def tree_graph(tree_sample):
    """
    Unrolls the curves of a TreeSample into a node-level rooted tree.

    Parameters
    ----------
    tree_sample : TreeSample
        Rooted subgraph from ``arborist.data.datasets``, built by
        ``build_tree_sample``.

    Returns
    -------
    xyz : numpy.ndarray
        Shape (N, 3) float32 node coordinates in microns, root at the origin.
    parents : numpy.ndarray
        Shape (N,) int64 parent index of each node, -1 for the root.
    """
    xyz = [np.zeros((1, 3))]
    parents = [-1]
    distal = [0]
    n = 1
    for i, curve in enumerate(tree_sample.curves, start=1):
        anchor = distal[max(int(tree_sample.parents[i]), 0)]
        pts = tree_sample.positions.prox_xyz[i] + np.cumsum(curve, axis=0)[1:]
        if len(pts):
            xyz.append(pts)
            parents.extend([anchor, *range(n, n + len(pts) - 1)])
            n += len(pts)
            anchor = n - 1
        distal.append(anchor)
    return np.concatenate(xyz).astype(np.float32), np.asarray(parents, dtype=np.int64)


def n_children(parents):
    """Number of children of each node."""
    return np.bincount(parents[1:], minlength=len(parents))


def take_nodes(xyz, parents, keep):
    """
    Restricts a graph to the nodes in ``keep``.

    Parameters
    ----------
    xyz : numpy.ndarray
        Shape (N, 3).
    parents : numpy.ndarray
        Shape (N,).
    keep : numpy.ndarray
        Shape (N,) bool; must hold the root and the parent of every kept
        node.

    Returns
    -------
    xyz : numpy.ndarray
    parents : numpy.ndarray
    """
    new_idxs = np.cumsum(keep) - 1
    new_parents = new_idxs[parents[keep][1:]]
    return xyz[keep], np.concatenate([[-1], new_parents]).astype(np.int64)


def subsample(xyz, parents, n_nodes, rng):
    """
    Reduces a graph to ``n_nodes`` nodes by removing random nodes that are
    not branch points and connecting the neighbors of each removed node.
    Leaves can be removed too, so branches also shrink from their tips. The
    root is always kept.

    Parameters
    ----------
    xyz : numpy.ndarray
        Shape (N, 3).
    parents : numpy.ndarray
        Shape (N,).
    n_nodes : int
        Number of nodes to keep; graphs with fewer are returned unchanged.
    rng : numpy.random.Generator
        Picks the removed nodes.

    Returns
    -------
    xyz : numpy.ndarray
    parents : numpy.ndarray
    """
    n_remove = len(parents) - n_nodes
    if n_remove <= 0:
        return xyz, parents
    parents = parents.copy()
    children = [set() for _ in parents]
    for i in range(1, len(parents)):
        children[parents[i]].add(i)
    keep = np.ones(len(parents), dtype=bool)
    # Removing a node can turn its parent into a removable node, so the
    # nodes are revisited in a new random order until enough are gone
    while n_remove > 0:
        for i in rng.permutation(np.flatnonzero(keep)[1:]):
            if len(children[i]) > 1:
                continue
            p = parents[i]
            children[p].discard(i)
            for c in children[i]:
                parents[c] = p
                children[p].add(c)
            keep[i] = False
            n_remove -= 1
            if n_remove == 0:
                break
    return take_nodes(xyz, parents, keep)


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


def adjacency(parents):
    """
    Symmetric (N, N) float32 adjacency matrix. As in the authors' code,
    every node with a neighbor also has a self-loop.
    """
    n = len(parents)
    adj = np.zeros((n, n), dtype=np.float32)
    idxs = np.arange(1, n)
    adj[idxs, parents[1:]] = adj[parents[1:], idxs] = 1
    if n > 1:
        adj[np.arange(n), np.arange(n)] = 1
    return adj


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
        adj[i, 1:n + 1, 1:n + 1] = adjacency(parents)
        pad_mask[i, :n + 1] = False
    adj[:, 0, 0] = 1

    xyz, adj, pad_mask = torch.from_numpy(xyz), torch.from_numpy(adj), torch.from_numpy(pad_mask)
    if min(sizes) == N:
        pe = laplacian_pe(adj[:, 1:, 1:], pe_dim)
    else:
        # Padded nodes would add eigenvalues of their own to the spectrum
        pe = torch.zeros(B, N, pe_dim)
        for i, n in enumerate(sizes):
            pe[i, :n] = laplacian_pe(adj[i:i + 1, 1:n + 1, 1:n + 1], pe_dim)[0]
    return xyz, pe, adj, pad_mask


def laplacian_pe(adj, pe_dim):
    """
    Positional encoding of each node: its entries in the eigenvectors of the
    normalized graph Laplacian, ordered by decreasing eigenvalue. As in the
    authors' code, the eigenvector with the largest eigenvalue is skipped.

    Parameters
    ----------
    adj : torch.Tensor
        Shape (B, N, N) adjacency matrices of graphs with the same number
        of nodes, see ``adjacency``.
    pe_dim : int
        Number of eigenvectors; zero-padded for graphs with too few nodes.

    Returns
    -------
    torch.Tensor
        Shape (B, N, pe_dim).
    """
    d = adj.sum(dim=-1).clamp(min=1) ** -0.5
    lap = torch.eye(adj.shape[-1], device=adj.device) - d[:, :, None] * adj * d[:, None, :]
    _, vecs = torch.linalg.eigh(lap)
    pe = vecs.flip(-1)[:, :, 1:pe_dim + 1]
    return F.pad(pe, (0, pe_dim - pe.shape[-1]))
