"""Shared sampling and bounded patch decoding for the three training stages."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import random

from arborist.data.augmentation import TreeSampleTransforms
from arborist.data.datasets import TreeSample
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


def _order(packs, size, rng):
    """Keep evaluation in exact pack order; bucket tree-only training by length."""
    if rng is None:
        return [(p, i) for p in packs for i in range(len(p.sites))]
    items = [(p, i) for p in packs for i in p.sample(rng)]
    if packs[0].data is not None:
        return [items[i] for i in rng.permutation(len(items))]
    items.sort(key=lambda item: len(item[0].trees[item[1]].curves) + random.uniform(0, 4))
    buckets = [items[i : i + size] for i in range(0, len(items), size)]
    random.shuffle(buckets)
    return [item for bucket in buckets for item in bucket]


def batches(packs: list[Pack], size: int, seed: int | None = None, device: str = "cpu"):
    """Produce aligned batches. Only patch work runs in threads; tree RNG is serial."""
    rng = None if seed is None else np.random.default_rng(seed)
    items = _order(packs, size, rng)
    transform = TreeSampleTransforms() if rng is not None else None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(items), size):
            rows = items[start : start + size]
            images = trees = labels = None
            if packs[0].data is not None:
                jobs = [
                    pool.submit(p.patch, i, None if rng is None else int(rng.integers(2**31 - 1)))
                    for p, i in rows
                ]
                images = torch.from_numpy(np.stack([job.result() for job in jobs])).to(device)
            if packs[0].trees is not None:
                trees = [p.trees[i] for p, i in rows]
                if transform is not None:
                    trees = [transform(tree) for tree in trees]
            if "label" in packs[0].sites[0]:
                labels = torch.tensor(
                    [[p.sites[i]["label"]] for p, i in rows], dtype=torch.float32, device=device
                )
            yield Batch(images, trees, labels)
