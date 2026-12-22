"""3D vision-only merge-detection backbones for 96^3 [img, skeleton_mask] patches:
- cnn3d: ``neuron_proofreader`` CNN3D with residual blocks and center pooling
- resnet3d: 3D ResNet-18 (Hara et al., 2018)
- convnext3d: 3D ConvNeXt-Tiny (Liu et al., 2022)
- vit3d: Pure patchify 3D ViT-S/16 (Dosovitskiy et al., 2020)
- swin3d: Hierarchical 3D Swin Transformer (Liu et al., 2021)
"""

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

VISION_MODEL_TYPES = ("cnn3d", "resnet3d", "convnext3d", "vit3d", "swin3d")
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
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_proj(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = self.pos_drop(torch.cat([cls, tokens], dim=1) + self.pos_embed)
        cls_out = self.norm(self.encoder(tokens))[:, 0]
        return self.head(self.drop(cls_out))


def _window_partition_3d(x: torch.Tensor, window_size: tuple[int, int, int]) -> torch.Tensor:
    b, d, h, w, c = x.shape
    wd, wh, ww = window_size
    x = x.view(b, d // wd, wd, h // wh, wh, w // ww, ww, c)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wd * wh * ww, c)


def _window_reverse_3d(
    windows: torch.Tensor,
    window_size: tuple[int, int, int],
    dims: tuple[int, int, int, int],
) -> torch.Tensor:
    b, d, h, w = dims
    wd, wh, ww = window_size
    x = windows.view(b, d // wd, h // wh, w // ww, wd, wh, ww, -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(b, d, h, w, -1)


def _shift_attention_mask_3d(
    padded_shape: tuple[int, int, int],
    window_size: tuple[int, int, int],
    shift_size: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    dp, hp, wp = padded_shape
    wd, wh, ww = window_size
    sd, sh, sw = shift_size
    img_mask = torch.zeros((1, dp, hp, wp, 1), device=device)
    d_slices = (slice(0, -wd), slice(-wd, -sd), slice(-sd, None)) if sd else (slice(None),)
    h_slices = (slice(0, -wh), slice(-wh, -sh), slice(-sh, None)) if sh else (slice(None),)
    w_slices = (slice(0, -ww), slice(-ww, -sw), slice(-sw, None)) if sw else (slice(None),)
    region_id = 0
    for ds in d_slices:
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, ds, hs, ws, :] = region_id
                region_id += 1
    mask_windows = _window_partition_3d(img_mask, window_size).squeeze(-1)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)


class _WindowAttention3D(nn.Module):
    """3D multi-head window self-attention with learned 3D relative position bias."""

    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int, int],
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        wd, wh, ww = window_size
        num_rel = (2 * wd - 1) * (2 * wh - 1) * (2 * ww - 1)
        self.relative_position_bias_table = nn.Parameter(torch.zeros(num_rel, num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords = torch.stack(
            torch.meshgrid(torch.arange(wd), torch.arange(wh), torch.arange(ww), indexing="ij")
        ).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += wd - 1
        rel[:, :, 1] += wh - 1
        rel[:, :, 2] += ww - 1
        rel[:, :, 0] *= (2 * wh - 1) * (2 * ww - 1)
        rel[:, :, 1] *= 2 * ww - 1
        self.register_buffer("relative_position_index", rel.sum(-1), persistent=False)

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bw, n, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(bw, n, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)

        idx = self.relative_position_index[:n, :n].reshape(-1)
        rel_bias = (
            self.relative_position_bias_table[idx]
            .view(n, n, self.num_heads)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        attn = attn + rel_bias
        if mask is not None:
            n_win = mask.shape[0]
            attn = attn.view(bw // n_win, n_win, self.num_heads, n, n)
            attn = (attn + mask.unsqueeze(1).unsqueeze(0)).view(-1, self.num_heads, n, n)

        attn = self.attn_drop(F.softmax(attn.float(), dim=-1).to(v.dtype))
        out = (attn @ v).transpose(1, 2).reshape(bw, n, c)
        return self.proj_drop(self.proj(out))


class _SwinBlock3D(nn.Module):
    """Single 3D Swin Transformer block (W-MSA or SW-MSA + GELU MLP)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: tuple[int, int, int],
        shift_size: tuple[int, int, int],
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _WindowAttention3D(
            dim, window_size, num_heads, attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, d, h, w, _ = x.shape
        wd, wh, ww = (min(ws, sz) for ws, sz in zip(self.window_size, (d, h, w)))
        sd, sh, sw = (
            0 if sz <= ws else sh_i
            for ws, sh_i, sz in zip((wd, wh, ww), self.shift_size, (d, h, w))
        )

        shortcut = x
        x_norm = self.norm1(x)
        pad_d = (wd - d % wd) % wd
        pad_h = (wh - h % wh) % wh
        pad_w = (ww - w % ww) % ww
        if pad_d or pad_h or pad_w:
            x_norm = F.pad(x_norm, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))
        _, dp, hp, wp, _ = x_norm.shape

        if sd or sh or sw:
            shifted = torch.roll(x_norm, shifts=(-sd, -sh, -sw), dims=(1, 2, 3))
            attn_mask = _shift_attention_mask_3d((dp, hp, wp), (wd, wh, ww), (sd, sh, sw), x.device)
        else:
            shifted, attn_mask = x_norm, None

        windows = _window_partition_3d(shifted, (wd, wh, ww))
        attn_windows = self.attn(windows, mask=attn_mask)
        shifted = _window_reverse_3d(attn_windows, (wd, wh, ww), (b, dp, hp, wp))
        if sd or sh or sw:
            shifted = torch.roll(shifted, shifts=(sd, sh, sw), dims=(1, 2, 3))
        if pad_d or pad_h or pad_w:
            shifted = shifted[:, :d, :h, :w, :].contiguous()

        x = shortcut + self.drop_path(shifted)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class _PatchMerging3D(nn.Module):
    """2x2x2 spatial downsampling projecting 8*C channels to 2*C."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(8 * dim)
        self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, d, h, w, _ = x.shape
        pad_d, pad_h, pad_w = d % 2, h % 2, w % 2
        if pad_d or pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))
        parts = [x[:, dz::2, dy::2, dx::2, :] for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]
        return self.reduction(self.norm(torch.cat(parts, dim=-1)))


class SwinTransformer3D(nn.Module):
    """Hierarchical 3D Swin Transformer classifier (Liu et al., 2021)."""

    def __init__(
        self,
        input_shape: Sequence[int] = DEFAULT_INPUT_SHAPE,
        patch_size: int = 4,
        embed_dim: int = 48,
        depths: Sequence[int] = (2, 2, 6, 2),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        window_size: int = 4,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        in_channels = int(input_shape[0])
        ws = (window_size, window_size, window_size)
        shift = (window_size // 2, window_size // 2, window_size // 2)
        self.config = {
            "model_type": "swin3d",
            "input_shape": list(input_shape),
            "patch_size": patch_size,
            "embed_dim": embed_dim,
            "depths": list(depths),
            "num_heads": list(num_heads),
            "window_size": window_size,
            "mlp_ratio": mlp_ratio,
            "drop_path_rate": drop_path_rate,
            "dropout": dropout,
        }

        self.patch_embed = nn.Conv3d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.patch_norm = nn.LayerNorm(embed_dim)
        dpr = torch.linspace(0.0, drop_path_rate, sum(depths)).tolist()

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        cursor = 0
        for i, (depth, heads) in enumerate(zip(depths, num_heads)):
            dim = embed_dim * (2**i)
            blocks = [
                _SwinBlock3D(
                    dim=dim,
                    num_heads=heads,
                    window_size=ws,
                    shift_size=(0, 0, 0) if j % 2 == 0 else shift,
                    mlp_ratio=mlp_ratio,
                    drop_path=dpr[cursor + j],
                )
                for j in range(depth)
            ]
            self.stages.append(nn.Sequential(*blocks))
            self.downsamples.append(_PatchMerging3D(dim) if i < len(depths) - 1 else nn.Identity())
            cursor += depth

        final_dim = embed_dim * (2 ** (len(depths) - 1))
        self.norm = nn.LayerNorm(final_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(final_dim, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_norm(self.patch_embed(x).permute(0, 2, 3, 4, 1))
        for stage, down in zip(self.stages, self.downsamples):
            x = down(stage(x))
        pooled = self.norm(x).mean(dim=(1, 2, 3))
        return self.head(self.drop(pooled))


_BUILDERS: dict[str, type[nn.Module]] = {
    "cnn3d": CNN3DDetector,
    "resnet3d": ResNet3D18,
    "convnext3d": ConvNeXt3D,
    "vit3d": StandardViT3D,
    "swin3d": SwinTransformer3D,
}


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
