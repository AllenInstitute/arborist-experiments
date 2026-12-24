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

GRAPH_BASELINES = ("graphdino", "morphvae", "tmd")
MODALITIES = {
    "resnet3d": "image",
    "arborist": "graph",
    "multimodal": "image_graph",
    **dict.fromkeys(GRAPH_BASELINES, "graph"),
}
ARBORIST_ARMS = {"flat5": ("flat", 5), "subtree": ("subtree", 3)}


@dataclass(frozen=True)
class Run:
    """One stage and seed. Only graph-dependent stages vary by radius."""

    model: str
    seed: int
    arm: str = "flat5"
    depth: int = 256

    @property
    def name(self) -> str:
        if self.model == "resnet3d":
            return f"{self.model}_s{self.seed}"
        if self.model in GRAPH_BASELINES:
            variant = "" if self.arm == "-" else f"_{self.arm}"
            return f"{self.model}{variant}_d{self.depth}_s{self.seed}"
        prefix = "resnet3d_" if self.model == "multimodal" else ""
        return f"{prefix}{self.arm}_d{self.depth}_s{self.seed}"

    @property
    def max_epochs(self) -> int:
        return 60 if self.model == "multimodal" else 120

    @property
    def patience(self) -> int:
        return {"image_graph": 25, "graph": 50, "image": 35}[MODALITIES[self.model]]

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

    vision_model_path: Path
    graph_model_path: Path

    def initialize(self, run: Run) -> MergeModel:
        """Warm-start the merge model from matching vision and graph checkpoints."""
        vision_model = self._load_ckpt(self.vision_model_path, run.seed)
        graph_model = self._load_ckpt(self.graph_model_path, run.seed)
        self._check_graph_config(graph_model, run)
        return warm_start(MergeModel, vision_model, graph_model)

    @staticmethod
    def _load_ckpt(path: Path, seed: int) -> dict:
        """Load weights on CPU and check the seed when run metadata is available."""
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        if "run" in ckpt and ckpt["run"]["seed"] != seed:
            raise ValueError(f"Expected checkpoints for seed {seed}")
        return ckpt

    @staticmethod
    def _check_graph_config(graph_model: dict, run: Run) -> None:
        """Check the graph radius and Arborist variant."""
        if "run" in graph_model and graph_model["run"]["depth"] != run.depth:
            raise ValueError(f"Expected a graph checkpoint at depth {run.depth}")

        config = graph_model["config"]["arborist"]
        arm = (config["graph_pooling"], config["graph_n_layers"])
        if arm != ARBORIST_ARMS[run.arm]:
            raise ValueError(f"Expected a {run.arm} graph checkpoint")
