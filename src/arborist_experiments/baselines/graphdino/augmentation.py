"""
Created on Thu December 3 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Augmentations that make the two views of a graph for GraphDINO pretraining
(Weis et al., 2023, TMLR): terminal branch deletion, subsampling, rotation,
node jitter and translation.
"""

import numpy as np

from arborist.data.augmentation import sample_orthogonal_matrix
from arborist_experiments.baselines.graphdino.graph import (
    subsample,
    take_nodes,
    terminal_branch_nodes,
)


class GraphAugmentations:
    """
    The paper's augmentations of a spatially-embedded graph: terminal branch
    deletion, subsampling, rotation, node jitter and translation. The
    defaults are the configuration of the authors' released checkpoint.

    Parameters
    ----------
    n_nodes : int, optional
        Number of nodes each view is subsampled to. Default is 200.
    jitter_sigma : float, optional
        Standard deviation (microns) of the noise added to each node.
        Default is 1.0.
    n_deleted_branches : int, optional
        Number of terminal branches that are truncated. Default is 10.
    translation_sigma : float, optional
        Standard deviation (microns) of the shift of the whole graph.
        Default is 10.0.
    rotate : bool, optional
        Whether to apply a random 3D rotation. The paper rotates about the
        axis orthogonal to the pia; rooted subgraphs have no such axis.
        Default is True.
    seed : int, optional
        Seed of the branch deletion, subsampling and translation; jitter
        and rotation use the global generators. Default is None.
    """

    def __init__(
        self,
        n_nodes=200,
        jitter_sigma=1.0,
        n_deleted_branches=10,
        translation_sigma=10.0,
        rotate=True,
        seed=None,
    ):
        self.n_nodes = n_nodes
        self.jitter_sigma = jitter_sigma
        self.n_deleted_branches = n_deleted_branches
        self.translation_sigma = translation_sigma
        self.rotate = rotate
        self.rng = np.random.default_rng(seed)

    def __call__(self, xyz, parents):
        """
        Parameters
        ----------
        xyz : numpy.ndarray
            Shape (N, 3).
        parents : numpy.ndarray
            Shape (N,), see ``graph.tree_graph``.

        Returns
        -------
        xyz : numpy.ndarray
        parents : numpy.ndarray
        """
        xyz, parents = self.delete_branches(xyz, parents)
        xyz, parents = subsample(xyz, parents, self.n_nodes, self.rng)

        # Rotate about the centroid without mirroring, then jitter each node.
        if self.rotate:
            rotation = sample_orthogonal_matrix(axes=(), p_rot=1.0)
            center = xyz.mean(axis=0)
            xyz = (xyz - center) @ rotation.T + center
        xyz = xyz + np.random.normal(0, self.jitter_sigma, xyz.shape)
        xyz = xyz + self.rng.normal(0, self.translation_sigma, 3)
        return xyz.astype(np.float32), parents

    def delete_branches(self, xyz, parents):
        """
        Truncates ``n_deleted_branches`` terminal branches, each from a
        random node along it. A truncation that would leave fewer than
        ``n_nodes`` nodes is skipped.
        """
        candidates = terminal_branch_nodes(parents)
        if not self.n_deleted_branches or not len(candidates):
            return xyz, parents
        child = np.full(len(parents), -1)
        child[parents[1:]] = np.arange(1, len(parents))
        keep = np.ones(len(parents), dtype=bool)
        n_kept = len(parents)
        for _ in range(self.n_deleted_branches):
            candidates = candidates[keep[candidates]]
            if not len(candidates):
                break
            branch = [self.rng.choice(candidates)]
            while child[branch[-1]] >= 0 and keep[child[branch[-1]]]:
                branch.append(child[branch[-1]])
            if n_kept - len(branch) >= self.n_nodes:
                keep[branch] = False
                n_kept -= len(branch)
        return take_nodes(xyz, parents, keep)
