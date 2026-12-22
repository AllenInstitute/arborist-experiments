"""Warm-start fusion or reconstruct a complete detector from its checkpoint."""

from collections.abc import Callable
from pathlib import Path

from neuron_proofreader.models.vision_models import ResNet3D18
import torch
from torch import nn

from .morphology import ArboristClassifier, arborist_kwargs_for_arm, load_arborist_weights
from .multimodal import MultimodalArborist


def warm_start(
    vision_path: Path, morph_path: Path, arm: str, *, seed: int, depth: int
) -> MultimodalArborist:
    """Start the reference experiment at the mean of two pretrained logits."""
    vision = torch.load(vision_path, weights_only=True, map_location="cpu")
    morph = torch.load(morph_path, weights_only=True, map_location="cpu")

    # Check the two runs before constructing the fused model.
    for checkpoint in (vision, morph):
        if "run" in checkpoint and checkpoint["run"]["seed"] != seed:
            raise ValueError(f"Expected checkpoints for seed {seed}")
    if "run" in morph and morph["run"]["depth"] != depth:
        raise ValueError(f"Expected a morphology checkpoint at depth {depth}")
    tree = morph["config"]["arborist"]
    expected = arborist_kwargs_for_arm(arm)
    if any(tree[k] != expected[k] for k in ("graph_pooling", "graph_n_layers")):
        raise ValueError(f"Expected a {arm} morphology checkpoint")

    # Each backbone knows how to restore its own classifier and readout.
    encoder = ResNet3D18.from_config({**vision["config"], "include_head": False})
    model = MultimodalArborist(encoder, arborist_kwargs=tree)
    encoder.load_classifier_weights(vision["state_dict"], model.img_head)
    load_arborist_weights(model.arborist, model.tree_head, morph["state_dict"])
    return model


def _legacy_fusion(config: dict) -> MultimodalArborist:
    """Recover the image encoder settings stored inline in earlier fused runs."""
    vision = ResNet3D18(
        input_shape=config["input_shape"],
        channels=config["resnet_channels"],
        layers=config["resnet_layers"],
        dropout=config["dropout"],
        include_head=False,
    )
    return MultimodalArborist(
        vision,
        dropout=config["dropout"],
        modality_dropout=config["modality_dropout"],
        arborist_kwargs=config["arborist_kwargs"],
    )


def load_model(
    path: Path,
    device: str = "cpu",
    *,
    vision_factory: Callable[[dict], nn.Module] = ResNet3D18.from_config,
) -> tuple[nn.Module, dict]:
    """Reload a detector, optionally supplying a custom encoder constructor."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    cfg = dict(state["config"])
    kind = cfg.pop("model_type")
    if kind == "GraphOnly":
        model = ArboristClassifier(cfg["arborist"])
    elif kind == "resnet3d":
        model = ResNet3D18.from_config(state["config"])
    elif kind == "multimodal_arborist":
        vision = vision_factory(cfg.pop("vision"))
        model = MultimodalArborist(vision, **cfg)
    elif kind == "multimodal_resnet3d_arborist_v2":
        model = _legacy_fusion(cfg)
    else:
        raise ValueError(f"Unsupported merge detector: {kind!r}")
    model.load_state_dict(state.pop("state_dict"))
    return model.to(device).eval(), state
