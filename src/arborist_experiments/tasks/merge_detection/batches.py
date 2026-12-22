"""Sample aligned sites and prepare inputs for training or evaluation."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import random

from arborist.data.augmentation import TreeSampleTransforms
from arborist.data.datasets import TreeSample
from neuron_proofreader.machine_learning.patch_transforms import PatchTransform
from neuron_proofreader.merge_proofreading import sampling
import numpy as np
import torch

from .packs import Pack, TRAIN, VAL


@dataclass
class Batch:
    images: torch.Tensor | None
    trees: list[TreeSample] | None
    labels: torch.Tensor | None

    @property
    def inputs(self) -> tuple:
        return tuple(x for x in (self.images, self.trees) if x is not None)


def training_packs(root: Path, model: str, depth: int) -> tuple[list[Pack], list[Pack]]:
    """Never open the curated test brain or IT2 while fitting a model."""
    packs = []
    for brain in (*TRAIN, VAL):
        pack = Pack.open(root, brain, model, depth)
        if {s["label"] for s in pack.sites} != {0, 1}:
            raise ValueError(f"{brain}: expected both merge and non-merge sites")
        packs.append(pack)
    if len({p.patch_shape for p in packs}) != 1:
        raise ValueError("All training and validation packs must use the same crop")
    return packs[:-1], packs[-1:]


def sample_sites(sites: list[dict], rng: np.random.Generator) -> np.ndarray:
    """Balance one brain's positives and negatives, capped at 1,000 sites."""
    positives, annotated, generated = [], [], []
    for i, site in enumerate(sites):
        if site["label"] == 1:
            positives.append(i)
        elif site.get("is_annotated", True):
            annotated.append(i)
        else:
            generated.append(i)

    # Use the same negative mix as the live proofreader dataset.
    available = min(len(positives), len(annotated) + len(generated))
    n_pos, n_neg = sampling.cap_class_counts(len(positives), available, 1000)
    pos = rng.choice(positives, size=n_pos, replace=False)
    neg = sampling.sample_negatives(annotated, generated, n_neg, rng)
    return np.concatenate((pos, neg))


def _order(packs, size, rng):
    """Keep evaluation in exact pack order; bucket tree-only training by length."""
    if rng is None:
        return [(p, i) for p in packs for i in range(len(p.sites))]
    items = [(p, i) for p in packs for i in sample_sites(p.sites, rng)]
    if packs[0].data is not None:
        return [items[i] for i in rng.permutation(len(items))]
    items.sort(key=lambda item: len(item[0].trees[item[1]].curves) + random.uniform(0, 4))
    buckets = [items[i : i + size] for i in range(0, len(items), size)]
    random.shuffle(buckets)
    return [item for bucket in buckets for item in bucket]


def _prepare_patch(pack: Pack, i: int, transform: PatchTransform, seed: int | None):
    """Decode and transform in a worker, independent of thread scheduling."""
    raw, mask = pack.raw_patch(i)
    rng = None if seed is None else np.random.default_rng(seed)
    return transform(raw, mask, rng)


def batches(packs: list[Pack], size: int, seed: int | None = None, device: str = "cpu"):
    """Build each modality from the same ordered rows, one batch at a time."""
    rng = None if seed is None else np.random.default_rng(seed)
    items = _order(packs, size, rng)
    patch_transform = PatchTransform(packs[0].patch_shape)
    tree_transform = TreeSampleTransforms() if rng is not None else None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(items), size):
            rows = items[start : start + size]
            images = trees = labels = None

            # Draw patch seeds before dispatch so worker order cannot affect them.
            if packs[0].data is not None:
                seeds = (
                    [None] * len(rows) if rng is None else rng.integers(2**31 - 1, size=len(rows))
                )
                jobs = [
                    pool.submit(_prepare_patch, p, i, patch_transform, s)
                    for (p, i), s in zip(rows, seeds)
                ]
                images = torch.from_numpy(np.stack([job.result() for job in jobs])).to(device)

            # Arborist's tree transforms use the process RNG, so apply them serially.
            if packs[0].trees is not None:
                trees = [p.trees[i] for p, i in rows]
                if tree_transform is not None:
                    trees = [tree_transform(tree) for tree in trees]
            if "label" in packs[0].sites[0]:
                labels = torch.tensor(
                    [[p.sites[i]["label"]] for p, i in rows], dtype=torch.float32, device=device
                )
            yield Batch(images, trees, labels)
