"""Shared patch dimensions, stochastic depth and transformer initialization."""

import torch
from torch import nn

DEFAULT_INPUT_SHAPE = (2, 96, 96, 96)


class DropPath(nn.Module):
    """Per-sample stochastic depth regularization."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask.div_(keep_prob)


def init_transformer_weights(model: nn.Module) -> None:
    """Initialize the convolutional patch projection and transformer blocks."""
    for layer in model.modules():
        if isinstance(layer, (nn.Conv3d, nn.Linear)):
            nn.init.trunc_normal_(layer.weight, std=0.02)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.LayerNorm):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)
