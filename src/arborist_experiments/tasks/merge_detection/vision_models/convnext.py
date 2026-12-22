"""3D ConvNeXt control."""

from collections.abc import Sequence

import torch
from torch import nn

from .common import DEFAULT_INPUT_SHAPE, DropPath


class _LayerNorm3d(nn.Module):
    """Channels-first LayerNorm over (B, C, D, H, W) tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)


class _ConvNeXtBlock3D(nn.Module):
    """7x7x7 depthwise conv -> LayerNorm -> inverted MLP -> LayerScale -> DropPath."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv3d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x).permute(0, 2, 3, 4, 1)
        x = self.pwconv2(self.act(self.pwconv1(self.norm(x))))
        x = (self.gamma * x).permute(0, 4, 1, 2, 3)
        return residual + self.drop_path(x)


class ConvNeXt3D(nn.Module):
    """3D ConvNeXt-Tiny classifier (Liu et al., 2022)."""

    def __init__(
        self,
        input_shape: Sequence[int] = DEFAULT_INPUT_SHAPE,
        depths: Sequence[int] = (3, 3, 9, 3),
        dims: Sequence[int] = (96, 192, 384, 768),
        kernel_size: int = 7,
        drop_path_rate: float = 0.1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        in_channels = int(input_shape[0])
        self.config = {
            "model_type": "convnext3d",
            "input_shape": list(input_shape),
            "depths": list(depths),
            "dims": list(dims),
            "kernel_size": kernel_size,
            "drop_path_rate": drop_path_rate,
            "dropout": dropout,
        }

        self.downsamples = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(in_channels, dims[0], kernel_size=4, stride=4),
                    _LayerNorm3d(dims[0]),
                )
            ]
        )
        for i in range(len(dims) - 1):
            self.downsamples.append(
                nn.Sequential(
                    _LayerNorm3d(dims[i]),
                    nn.Conv3d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                )
            )

        dpr = torch.linspace(0.0, drop_path_rate, sum(depths)).tolist()
        cursor = 0
        self.stages = nn.ModuleList()
        for dim, depth in zip(dims, depths):
            self.stages.append(
                nn.Sequential(
                    *[
                        _ConvNeXtBlock3D(dim, kernel_size=kernel_size, drop_path=dpr[cursor + j])
                        for j in range(depth)
                    ]
                )
            )
            cursor += depth

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(dims[-1], 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for down, stage in zip(self.downsamples, self.stages):
            x = stage(down(x))
        x = self.norm(x.mean(dim=(2, 3, 4)))
        return self.head(self.drop(x))
