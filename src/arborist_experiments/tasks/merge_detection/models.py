"""Construct and reload models without importing unrelated baseline packages."""

from pathlib import Path

from arborist.models.arborist import ArboristEncoder
import torch
from torch import nn

from .multimodal import (
    MultimodalResNetArborist,
    arborist_kwargs_for_arm,
    build_multimodal_from_config,
)
from .vision_models import build_vision_model_from_config


class ArboristClassifier(nn.Module):
    """Morphology-only control with the same linear readout used for fusion."""

    def __init__(self, arborist: dict):
        super().__init__()
        self.encoder = ArboristEncoder(**arborist)
        self.head = nn.Linear(self.encoder.embed_dim, 1)
        self.config = {"model_type": "GraphOnly", "arborist": self.encoder.config}

    def forward(self, trees):
        return self.head(self.encoder(trees))


def warm_start(
    vision_path: Path, morph_path: Path, arm: str, *, seed: int, depth: int
) -> MultimodalResNetArborist:
    """Start at the mean of the matching vision and morphology logits."""
    vision = torch.load(vision_path, weights_only=True, map_location="cpu")
    morph = torch.load(morph_path, weights_only=True, map_location="cpu")
    for checkpoint in (vision, morph):
        if "run" in checkpoint and checkpoint["run"]["seed"] != seed:
            raise ValueError(f"Expected checkpoints for seed {seed}")
    if "run" in morph and morph["run"]["depth"] != depth:
        raise ValueError(f"Expected a morphology checkpoint at depth {depth}")
    cfg = vision["config"]
    tree = morph["config"]["arborist"]
    expected = arborist_kwargs_for_arm(arm)
    if cfg["model_type"] != "resnet3d" or any(
        tree[k] != expected[k] for k in ("graph_pooling", "graph_n_layers")
    ):
        raise ValueError(f"Expected ResNet-3D and {arm} checkpoints")
    model = MultimodalResNetArborist(
        input_shape=cfg["input_shape"],
        resnet_channels=cfg["channels"],
        resnet_layers=cfg["layers"],
        arborist_kwargs=tree,
    )
    model.load_pretrained_encoders(vision["state_dict"], morph["state_dict"])
    return model


def load_model(path: Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    """Reload a single best checkpoint without the original pretrained models."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    cfg = state["config"]
    kind = cfg["model_type"]
    if kind == "GraphOnly":
        model = ArboristClassifier(cfg["arborist"])
    elif kind == "multimodal_resnet3d_arborist_v2":
        model = build_multimodal_from_config(cfg)
    else:
        model = build_vision_model_from_config(cfg)
    model.load_state_dict(state.pop("state_dict"))
    return model.to(device).eval(), state
