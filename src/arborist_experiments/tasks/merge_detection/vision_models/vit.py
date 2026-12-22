"""Patch-based 3D vision transformer control."""

from collections.abc import Sequence

import torch
from torch import nn

from .common import DEFAULT_INPUT_SHAPE, init_transformer_weights


class StandardViT3D(nn.Module):
    """Pure patchify 3D Vision Transformer (ViT-S/16, Dosovitskiy et al., 2020)."""

    def __init__(
        self,
        input_shape: Sequence[int] = DEFAULT_INPUT_SHAPE,
        patch_size: int = 16,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        in_channels, d, h, w = (int(v) for v in input_shape)
        if d % patch_size or h % patch_size or w % patch_size:
            raise ValueError(
                f"input_shape {input_shape} must be divisible by patch_size={patch_size}"
            )
        num_patches = (d // patch_size) * (h // patch_size) * (w // patch_size)
        self.config = {
            "model_type": "vit3d",
            "input_shape": list(input_shape),
            "patch_size": patch_size,
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "mlp_ratio": mlp_ratio,
            "dropout": dropout,
        }

        self.patch_proj = nn.Conv3d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        init_transformer_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_proj(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = self.pos_drop(torch.cat([cls, tokens], dim=1) + self.pos_embed)
        cls_out = self.norm(self.encoder(tokens))[:, 0]
        return self.head(self.drop(cls_out))
