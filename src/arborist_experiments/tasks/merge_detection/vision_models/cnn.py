"""Production CNN control and the ResNet-18 used by multimodal Arborist."""

from collections.abc import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from .common import DEFAULT_INPUT_SHAPE


class CNN3DDetector(nn.Module):
    """Config wrapper around ``neuron_proofreader``'s residual ``CNN3D``."""

    def __init__(
        self,
        input_shape: Sequence[int] = DEFAULT_INPUT_SHAPE,
        block_type: str = "res",
        base_channels: int = 16,
        depth: int = 5,
        max_channels: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        from neuron_proofreader.models.vision_models import CNN3D

        self.net = CNN3D(
            tuple(input_shape),
            base_channels=base_channels,
            block_type=block_type,
            depth=depth,
            dropout=dropout,
            max_channels=max_channels,
            output_dim=1,
        )
        self.config = {
            "model_type": "cnn3d",
            "input_shape": list(input_shape),
            "block_type": block_type,
            "base_channels": base_channels,
            "depth": depth,
            "max_channels": max_channels,
            "dropout": dropout,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _BasicBlock3D(nn.Module):
    """Two 3x3x3 convolutions with BatchNorm3d, ReLU, and residual shortcut."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_ch == out_ch
            else nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResNet3D18(nn.Module):
    """3D ResNet-18 classifier / feature encoder (Hara et al., 2018)."""

    def __init__(
        self,
        input_shape: Sequence[int] = DEFAULT_INPUT_SHAPE,
        channels: Sequence[int] = (64, 128, 256, 512),
        layers: Sequence[int] = (2, 2, 2, 2),
        dropout: float = 0.1,
        include_head: bool = True,
    ) -> None:
        super().__init__()
        in_channels = int(input_shape[0])
        self.feature_dim = int(channels[-1])
        self.include_head = include_head
        self.config = {
            "model_type": "resnet3d",
            "input_shape": list(input_shape),
            "channels": list(channels),
            "layers": list(layers),
            "dropout": dropout,
        }
        if not include_head:
            self.config["include_head"] = False

        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, channels[0], kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )
        in_ch = channels[0]
        stages = []
        for stage_idx, (out_ch, num_blocks) in enumerate(zip(channels, layers)):
            stride = 1 if stage_idx == 0 else 2
            blocks = [_BasicBlock3D(in_ch, out_ch, stride=stride)]
            for _ in range(1, num_blocks):
                blocks.append(_BasicBlock3D(out_ch, out_ch, stride=1))
            stages.append(nn.Sequential(*blocks))
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)

        if include_head:
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(1),
                nn.Dropout(dropout),
                nn.Linear(channels[-1], 1),
            )
        else:
            self.head = nn.Identity()
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Returns pooled (B, feature_dim) features before the linear head."""
        return F.adaptive_avg_pool3d(self.stages(self.stem(x)), 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.include_head:
            return self.encode(x)
        return self.head(self.stages(self.stem(x)))
