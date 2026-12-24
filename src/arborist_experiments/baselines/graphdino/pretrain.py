"""
Created on Tue December 8 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Self-supervised pretraining of the GraphDINO encoder with the optimization
of the paper (Weis et al., 2023, TMLR) and the authors' code: Adam, a
linear learning-rate warmup followed by an exponential decay, and a
teacher update after every step.

    graphs = [tree_graph(s) for s in tree_samples]
    pretrainer = pretrain(GraphDINO(), graphs, out_dir)
    encoder = GraphDINO.load(os.path.join(out_dir, "graphdino_encoder.pth"))
"""

import os
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from arborist_experiments.baselines.graphdino.augmentation import GraphAugmentations
from arborist_experiments.baselines.graphdino.distillation import GraphDINOPretrainer
from arborist_experiments.baselines.graphdino.graph import collate_graphs, subsample

class ViewDataset(Dataset):
    """
    Two augmented views of each graph. As in the authors' code, the graphs
    are subsampled once to ``max_nodes`` nodes to speed up the
    augmentations.

    Parameters
    ----------
    graphs : List[Tuple[numpy.ndarray, numpy.ndarray]]
        (xyz, parents) pairs, see ``graph.tree_graph``.
    augment : GraphAugmentations
        Makes the views.
    min_nodes : int, optional
        Graphs with fewer nodes are left out. Defaults to
        ``augment.n_nodes`` as in the authors' code, so that every view has
        exactly that many nodes; smaller graphs are neither subsampled nor
        have branches deleted.
    max_nodes : int, optional
        Default is 1000.
    seed : int, optional
        Seed of the one-time subsampling. Default is None.
    """

    def __init__(self, graphs, augment, min_nodes=None, max_nodes=1000, seed=None):
        rng = np.random.default_rng(seed)
        min_nodes = augment.n_nodes if min_nodes is None else min_nodes
        self.graphs = [
            subsample(xyz, parents, max_nodes, rng)
            for xyz, parents in graphs
            if len(parents) >= min_nodes
        ]
        self.augment = augment

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        xyz, parents = self.graphs[idx]
        return self.augment(xyz, parents), self.augment(xyz, parents)


def collate_views(batch, pe_dim):
    """
    Batches [(view1, view2), ...] as the first views followed by the second
    views. Run by the workers, which spreads the eigendecompositions of the
    positional encodings over processes.
    """
    views1, views2 = zip(*batch)
    return collate_graphs([*views1, *views2], pe_dim)


def seed_worker(worker_id):
    """Workers are copies of the dataset, so each needs its own generator."""
    info = get_worker_info()
    info.dataset.augment.rng = np.random.default_rng(info.seed)


def learning_rate(step, lr, max_iter, decay=0.5):
    """
    Learning rate of a training step: a linear warmup to ``lr`` over the
    first 2% of the steps, then an exponential decay by ``decay`` every 20%
    of the steps.

    Parameters
    ----------
    step : int
        Step index, starting at 0.
    lr : float
        Peak learning rate.
    max_iter : int
        Number of training steps.
    decay : float, optional
        Default is 0.5.

    Returns
    -------
    float
    """
    warmup = max(max_iter // 50, 1)
    if step < warmup:
        return lr * (step + 1) / warmup
    return lr * decay ** ((step - warmup) / max(max_iter // 5, 1))


def pretrain(
    encoder,
    graphs,
    out_dir,
    augment=None,
    min_nodes=None,
    max_iter=100000,
    batch_size=64,
    lr=1e-4,
    num_workers=6,
    save_every=10000,
    log_every=100,
    device=None,
    seed=None,
    **pretrainer_kwargs,
):
    """
    Pretrains a GraphDINO encoder and saves it to
    ``out_dir/graphdino_encoder.pth``, readable with ``GraphDINO.load``. As
    in the paper, the saved encoder is the student after the last step.

    Parameters
    ----------
    encoder : GraphDINO
        Encoder to pretrain, in place.
    graphs : List[Tuple[numpy.ndarray, numpy.ndarray]]
        Training graphs as (xyz, parents) pairs, see ``graph.tree_graph``.
    out_dir : str
        Directory the checkpoints are written to.
    augment : GraphAugmentations, optional
        Defaults to ``GraphAugmentations`` with the encoder's ``n_nodes``.
    min_nodes : int, optional
        Graphs with fewer nodes are left out; defaults to the augmentations'
        ``n_nodes``, see ``ViewDataset``.
    max_iter : int, optional
        Number of training steps. Default is 100000.
    batch_size : int, optional
        Default is 64.
    lr : float, optional
        Peak learning rate, see ``learning_rate``. Default is 1e-4.
    num_workers : int, optional
        Processes that augment the graphs. Default is 6.
    save_every : int, optional
        Steps between checkpoints of the whole pretrainer, written to
        ``out_dir/graphdino_pretrainer.pth``. Default is 10000.
    log_every : int, optional
        Steps between printed losses. Default is 100.
    device : str or torch.device, optional
        Defaults to the GPU if there is one.
    seed : int, optional
        Seed for the initial graph subsampling and single-process view generation.
    **pretrainer_kwargs
        Forwarded to ``GraphDINOPretrainer``.

    Returns
    -------
    GraphDINOPretrainer
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    augment = augment or GraphAugmentations(n_nodes=encoder.n_nodes, seed=seed)
    dataset = ViewDataset(graphs, augment, min_nodes=min_nodes, seed=seed)
    print(f"Pretraining on {len(dataset)} of {len(graphs)} graphs")
    if len(dataset) < batch_size:
        minimum = augment.n_nodes if min_nodes is None else min_nodes
        raise ValueError(
            f"GraphDINO needs {batch_size} training graphs with at least {minimum} nodes; "
            f"found {len(dataset)}"
        )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        collate_fn=partial(collate_views, pe_dim=encoder.pe_dim),
        worker_init_fn=seed_worker,
        persistent_workers=num_workers > 0,
    )

    pretrainer = GraphDINOPretrainer(encoder, **pretrainer_kwargs).to(device).train()
    optimizer = torch.optim.Adam([p for p in pretrainer.parameters() if p.requires_grad], lr=0.0)
    os.makedirs(out_dir, exist_ok=True)

    step, running_loss = 0, 0.0
    while step < max_iter:
        for inputs in loader:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, lr, max_iter)
            loss = pretrainer(*inputs)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            pretrainer.update_teacher()

            step += 1
            running_loss += loss.item()
            if step % log_every == 0:
                print(
                    f"step {step}/{max_iter} | loss {running_loss / log_every:.4f} "
                    f"| lr {optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
                running_loss = 0.0
            if step % save_every == 0:
                ckpt = {"step": step, "state_dict": pretrainer.state_dict()}
                torch.save(ckpt, os.path.join(out_dir, "graphdino_pretrainer.pth"))
            if step == max_iter:
                break
    encoder.save(os.path.join(out_dir, "graphdino_encoder.pth"))
    return pretrainer
