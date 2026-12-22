"""Hierarchical 3D vision transformer with shifted windows."""

from collections.abc import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from .common import DEFAULT_INPUT_SHAPE, DropPath, init_transformer_weights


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
        init_transformer_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_norm(self.patch_embed(x).permute(0, 2, 3, 4, 1))
        for stage, down in zip(self.stages, self.downsamples):
            x = down(stage(x))
        pooled = self.norm(x).mean(dim=(1, 2, 3))
        return self.head(self.drop(pooled))
