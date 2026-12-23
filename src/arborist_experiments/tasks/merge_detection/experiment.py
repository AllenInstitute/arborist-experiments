"""Dataset splits, model variants and stage settings for the merge benchmark."""

from dataclasses import dataclass
from pathlib import Path

from neuron_proofreader.machine_learning.finetuning import warm_start
from neuron_proofreader.merge_proofreading.merge_packs import MergePack, PackedMergeLoader
from neuron_proofreader.models.multimodal_arborist import MultimodalArborist
from neuron_proofreader.models.proofreading_models import MergeModel
import torch

TRAIN = ("653159", "715345", "730902", "750318", "751473", "794491", "802449")
VAL = "789202"
TEST = "794495"
BENCHMARK = "794495_unet_it2_sparse"

MODALITIES = {"resnet3d": "image", "arborist": "graph", "multimodal": "image_graph"}
ARBORIST_ARMS = {"flat5": ("flat", 5), "subtree": ("subtree", 3)}


@dataclass(frozen=True)
class Run:
    """One stage and seed. Only morphology-dependent stages vary by radius."""

    model: str
    seed: int
    arm: str = "flat5"
    depth: int = 256

    @property
    def name(self) -> str:
        if self.model == "resnet3d":
            return f"{self.model}_s{self.seed}"
        prefix = "resnet3d_" if self.model == "multimodal" else ""
        return f"{prefix}{self.arm}_d{self.depth}_s{self.seed}"

    @property
    def max_epochs(self) -> int:
        return 60 if self.model == "multimodal" else 120

    @property
    def patience(self) -> int:
        return {"multimodal": 25, "arborist": 50, "resnet3d": 35}[self.model]

    @property
    def arborist_kwargs(self) -> dict:
        """Five global layers, or three global after two local layers."""
        pooling, layers = ARBORIST_ARMS[self.arm]
        return {
            **MultimodalArborist.DEFAULT_ARBORIST_KWARGS,
            "graph_pooling": pooling,
            "graph_n_layers": layers,
        }

    def loaders(self, root: Path, batch_size: int):
        """Open only training and validation brains, never test or IT2."""
        modality = MODALITIES[self.model]
        train = [
            MergePack.open(root, brain, modality, self.depth, split="train") for brain in TRAIN
        ]
        val = MergePack.open(root, VAL, modality, self.depth, split="val")
        if train[0].patch_shape != val.patch_shape:
            raise ValueError("Training and validation packs must use the same crop")
        return PackedMergeLoader(train, batch_size, seed=self.seed), PackedMergeLoader([val], 32)


@dataclass(frozen=True)
class Pretrained:
    """The seed-matched checkpoints needed to start a fusion run."""

    vision: Path
    morphology: Path

    def initialize(self, run: Run):
        """Check the requested seed, radius and arm before combining weights."""
        vision = torch.load(self.vision, weights_only=True, map_location="cpu")
        morph = torch.load(self.morphology, weights_only=True, map_location="cpu")
        for checkpoint in (vision, morph):
            if "run" in checkpoint and checkpoint["run"]["seed"] != run.seed:
                raise ValueError(f"Expected checkpoints for seed {run.seed}")
        if "run" in morph and morph["run"]["depth"] != run.depth:
            raise ValueError(f"Expected a morphology checkpoint at depth {run.depth}")
        tree = morph["config"]["arborist"]
        expected = run.arborist_kwargs
        if any(tree[k] != expected[k] for k in ("graph_pooling", "graph_n_layers")):
            raise ValueError(f"Expected a {run.arm} morphology checkpoint")
        return warm_start(MergeModel, vision, morph)
