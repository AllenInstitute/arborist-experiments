"""Vision-only models, indexed by their checkpoint names."""

from collections.abc import Sequence
from typing import Any

from torch import nn

from .cnn import CNN3DDetector, ResNet3D18
from .common import DEFAULT_INPUT_SHAPE
from .convnext import ConvNeXt3D
from .swin import SwinTransformer3D
from .vit import StandardViT3D

_BUILDERS: dict[str, type[nn.Module]] = {
    "cnn3d": CNN3DDetector,
    "resnet3d": ResNet3D18,
    "convnext3d": ConvNeXt3D,
    "vit3d": StandardViT3D,
    "swin3d": SwinTransformer3D,
}
VISION_MODEL_TYPES = tuple(_BUILDERS)


def build_vision_model(
    model_type: str,
    input_shape: Sequence[int] = DEFAULT_INPUT_SHAPE,
    **kwargs: Any,
) -> nn.Module:
    """Constructs one of the 5 vision-only merge detectors by name."""
    if model_type not in _BUILDERS:
        raise ValueError(
            f"Unknown vision model {model_type!r}; expected one of {VISION_MODEL_TYPES}."
        )
    return _BUILDERS[model_type](input_shape=input_shape, **kwargs)


def build_vision_model_from_config(config: dict[str, Any]) -> nn.Module:
    """Reconstructs a vision detector from its saved ``config`` dict."""
    cfg = dict(config)
    model_type = cfg.pop("model_type")
    return build_vision_model(model_type, **cfg)
