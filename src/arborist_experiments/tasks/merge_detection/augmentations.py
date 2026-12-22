"""Adaptive-asinh normalization and 3D microscopy augmentations for 96^3
[img, skeleton_mask] patches:
  - Per-patch ``asinh((I - p50) / (4 * s_bg))`` over strictly positive voxels
  - Joint geometric symmetries on [img, mask]: center shift (+-5 vox),
    3D reflections, and anisotropy-preserving XY 90-degree rotations
  - Linear-space intensity perturbations prior to asinh compression:
    (offset, scale) jitter, smooth 3D bias field, Gaussian noise/blur, and
    low-probability Z-section dropout
"""

import dataclasses

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

_BIAS_GRID_SIZE = 4


@dataclasses.dataclass(frozen=True)
class BackgroundStats:
    """Background median and spread estimated from strictly positive voxels."""

    median: float
    scale: float


@dataclasses.dataclass(frozen=True)
class AdaptiveAsinhNormalization:
    """Per-patch ``asinh((I - p50) / (scale_multiplier * s_bg))`` over I > 0."""

    scale_multiplier: float = 4.0
    min_background_scale: float = 1.0

    def compute_stats(self, values: np.ndarray) -> BackgroundStats:
        """Computes ``(median, s_bg)`` from strictly positive voxels."""
        flat = np.asarray(values, dtype=np.float32).reshape(-1)
        positive = flat[flat > 0.0]
        if positive.size == 0:
            return BackgroundStats(median=0.0, scale=self.min_background_scale)
        p50, p90 = np.percentile(positive, [50.0, 90.0])
        scale = max(float(p90 - p50), self.min_background_scale)
        return BackgroundStats(median=float(p50), scale=scale)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Normalizes raw intensities to float32."""
        bg = self.compute_stats(values)
        denom = np.float32(self.scale_multiplier * bg.scale)
        return np.arcsinh((values.astype(np.float32) - np.float32(bg.median)) / denom)


_ADAPTIVE_ASINH = AdaptiveAsinhNormalization()


@dataclasses.dataclass(frozen=True)
class VisionAugmentConfig:
    """Intensity and spatial augmentation parameters for 3D microscopy patches."""

    max_voxel_shift: int = 5
    norm_offset_jitter: float = 0.4
    norm_scale_jitter: float = 0.5
    bias_field_max: float = 0.15
    noise_std_max: float = 0.15
    blur_prob: float = 0.25
    blur_sigma_range: tuple[float, float] = (0.3, 0.8)
    z_dropout_prob: float = 0.10


def center_crop(arr: np.ndarray, patch_shape: tuple[int, int, int]) -> np.ndarray:
    """Center-crops a 3D (Z, Y, X) array to ``patch_shape``."""
    starts = tuple((s - p) // 2 for s, p in zip(arr.shape, patch_shape))
    return arr[
        starts[0] : starts[0] + patch_shape[0],
        starts[1] : starts[1] + patch_shape[1],
        starts[2] : starts[2] + patch_shape[2],
    ]


def _random_crop_pair(
    raw: np.ndarray,
    mask: np.ndarray,
    patch_shape: tuple[int, int, int],
    max_shift: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    starts = []
    for dim_size, target in zip(raw.shape, patch_shape):
        center_lo = (dim_size - target) // 2
        hi_shift = min(max_shift, center_lo, dim_size - target - center_lo)
        shift = int(rng.integers(-hi_shift, hi_shift + 1)) if hi_shift > 0 else 0
        starts.append(center_lo + shift)
    slices = tuple(slice(s, s + p) for s, p in zip(starts, patch_shape))
    return raw[slices], mask[slices]


def _apply_geometric_symmetries(
    raw: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    for axis in (0, 1, 2):
        if rng.random() < 0.5:
            raw = np.flip(raw, axis=axis)
            mask = np.flip(mask, axis=axis)
    k = int(rng.integers(0, 4))
    if k:
        raw = np.rot90(raw, k=k, axes=(1, 2))
        mask = np.rot90(mask, k=k, axes=(1, 2))
    return np.ascontiguousarray(raw), np.ascontiguousarray(mask)


def _smooth_bias_field(
    shape: tuple[int, int, int], amp_max: float, rng: np.random.Generator
) -> np.ndarray:
    amp = float(rng.uniform(0.0, amp_max))
    if amp == 0.0:
        return np.zeros(shape, dtype=np.float32)
    coarse = rng.uniform(
        -amp, amp, size=(1, 1, _BIAS_GRID_SIZE, _BIAS_GRID_SIZE, _BIAS_GRID_SIZE)
    ).astype(np.float32)
    coarse -= coarse.mean()
    upsampled = F.interpolate(
        torch.from_numpy(coarse), size=shape, mode="trilinear", align_corners=True
    )
    return upsampled[0, 0].numpy()


def _apply_linear_intensity_augs(
    img: np.ndarray, cfg: VisionAugmentConfig, rng: np.random.Generator
) -> np.ndarray:
    if cfg.norm_offset_jitter > 0.0 or cfg.norm_scale_jitter > 0.0:
        delta = float(rng.uniform(-cfg.norm_offset_jitter, cfg.norm_offset_jitter))
        log_scale = float(rng.uniform(-cfg.norm_scale_jitter, cfg.norm_scale_jitter))
        img = (img - delta) / np.float32(np.exp(log_scale))

    if cfg.bias_field_max > 0.0:
        img = img + _smooth_bias_field(img.shape, cfg.bias_field_max, rng)
    if cfg.noise_std_max > 0.0:
        sigma = float(rng.uniform(0.0, cfg.noise_std_max))
        if sigma > 0.0:
            img = img + rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    if cfg.blur_prob > 0.0 and rng.random() < cfg.blur_prob:
        blur_sigma = float(rng.uniform(*cfg.blur_sigma_range))
        img = ndimage.gaussian_filter(img, sigma=blur_sigma)
    return img


def _drop_random_z_slices(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    depth = img.shape[0]
    span = int(rng.integers(1, 3))
    z0 = int(rng.integers(0, max(depth, 1)))
    img[z0 : min(z0 + span, depth)] = 0.0
    return img


def prepare_eval_patch(
    raw: np.ndarray,
    mask: np.ndarray,
    patch_shape: tuple[int, int, int] = (96, 96, 96),
) -> np.ndarray:
    """Center-crops, applies ``AdaptiveAsinhNormalization``, and stacks [img, mask]."""
    if tuple(raw.shape) != patch_shape:
        raw = center_crop(raw, patch_shape)
        mask = center_crop(mask, patch_shape)
    img = _ADAPTIVE_ASINH(raw)
    return np.stack([img, mask.astype(np.float32, copy=False)], axis=0)


def prepare_train_patch(
    raw: np.ndarray,
    mask: np.ndarray,
    patch_shape: tuple[int, int, int] = (96, 96, 96),
    cfg: VisionAugmentConfig = VisionAugmentConfig(),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Applies joint geometric augs, linear-space intensity augs, and asinh scaling."""
    rng = rng if rng is not None else np.random.default_rng()

    # Joint spatial crop shift and anisotropy-preserving symmetries
    raw, mask = _random_crop_pair(raw, mask, patch_shape, cfg.max_voxel_shift, rng)
    raw, mask = _apply_geometric_symmetries(raw, mask, rng)

    # Linear standardize -> intensity augs -> asinh compression -> optional Z-drop
    bg = _ADAPTIVE_ASINH.compute_stats(raw)
    img = (raw.astype(np.float32) - np.float32(bg.median)) / np.float32(bg.scale)
    img = _apply_linear_intensity_augs(img, cfg, rng)
    img = np.arcsinh(img / np.float32(_ADAPTIVE_ASINH.scale_multiplier))
    if cfg.z_dropout_prob > 0.0 and rng.random() < cfg.z_dropout_prob:
        img = _drop_random_z_slices(img, rng)

    return np.stack(
        [img.astype(np.float32, copy=False), mask.astype(np.float32, copy=False)],
        axis=0,
    )
