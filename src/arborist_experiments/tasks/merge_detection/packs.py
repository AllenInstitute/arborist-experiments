"""On-disk paired uint16 microscopy, bit-packed masks and Arborist trees."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import zlib

import numpy as np
import torch
from arborist.data.datasets import TreeSample, build_tree_sample

TRAIN = ("653159", "715345", "730902", "750318", "751473", "794491", "802449")
VAL = "789202"
TEST = "794495"
BENCHMARK = "794495_unet_it2_sparse"


def encode_patch(raw: np.ndarray, mask: np.ndarray) -> bytes:
    """Compresses a (Z, Y, X) uint16 raw window and boolean mask into one blob."""
    if raw.ndim != 3 or raw.shape != mask.shape:
        raise ValueError("Raw image and mask must share one ZYX window")
    raw_u16 = np.ascontiguousarray(raw, dtype=np.uint16)
    mask_packed = np.packbits(np.ascontiguousarray(mask > 0, dtype=np.uint8).ravel())
    return zlib.compress(raw_u16.tobytes() + mask_packed.tobytes(), level=1)


def decode_patch(blob: bytes, window_shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Decompresses a blob written by ``encode_patch`` into ``(raw_u16, mask_u8)``."""
    payload = zlib.decompress(blob)
    n_vox = int(np.prod(window_shape))
    raw_nbytes = n_vox * 2
    if len(payload) != raw_nbytes + (n_vox + 7) // 8:
        raise ValueError("Patch bytes do not match the indexed window shape")
    raw = np.frombuffer(payload, dtype=np.uint16, count=n_vox).reshape(window_shape).copy()
    packed = np.frombuffer(payload, dtype=np.uint8, offset=raw_nbytes)
    mask = np.unpackbits(packed, count=n_vox).reshape(window_shape)
    return raw, mask


def write_patch_pack(
    root: Path,
    name: str,
    window_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    records: Iterable[tuple[Mapping[str, Any], bytes]],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Streams ``<name>.bin`` chunk-by-chunk, then writes ``<name>.json``."""
    root.mkdir(parents=True, exist_ok=True)
    sites: list[dict[str, Any]] = []
    offset = 0
    with (root / f"{name}.bin").open("wb") as f:
        for meta, blob in records:
            nbytes = len(blob)
            f.write(blob)
            sites.append({**meta, "offset": offset, "nbytes": nbytes})
            offset += nbytes

    index = {
        "name": name,
        "window_shape": list(window_shape),
        "patch_shape": list(patch_shape),
        "num_sites": len(sites),
        "total_bytes": offset,
        "metadata": dict(metadata or {}),
        "sites": sites,
    }
    (root / f"{name}.json").write_text(json.dumps(index, indent=2))


def tree_pack_path(patch_root: Path, pack_name: str, depth: int) -> Path:
    """Returns ``<patch_root>/<pack_name>_trees_d<depth>.pt``."""
    return patch_root / f"{pack_name}_trees_d{depth}.pt"


def save_tree_pack(path: Path, trees: Sequence[TreeSample], voxels: Sequence) -> None:
    """Serializes ``TreeSample``s as a pure tensor dictionary (weights_only-safe)."""
    # Pack variable-length curves and tree boundaries into flat arrays.
    curves_all: list[np.ndarray] = []
    curve_lens: list[int] = []
    tree_num_curves: list[int] = []
    parents_all: list[np.ndarray] = []

    for tree in trees:
        n_curves = len(tree.curves)
        tree_num_curves.append(n_curves)
        if n_curves > 0:
            for curve in tree.curves:
                arr = np.asarray(curve, dtype=np.float32)
                curves_all.append(arr)
                curve_lens.append(len(arr))
            parents_all.append(np.asarray(tree.parents[1:], dtype=np.int32))

    curves_flat = (
        np.concatenate(curves_all, axis=0) if curves_all else np.zeros((0, 3), dtype=np.float32)
    )
    parents_flat = (
        np.concatenate(parents_all, axis=0) if parents_all else np.zeros((0,), dtype=np.int32)
    )
    payload = {
        "voxel_zyx": torch.tensor(voxels, dtype=torch.int64),
        "curves_flat": torch.from_numpy(np.ascontiguousarray(curves_flat)),
        "curve_lens": torch.tensor(curve_lens, dtype=torch.int32),
        "tree_num_curves": torch.tensor(tree_num_curves, dtype=torch.int32),
        "parents_flat": torch.from_numpy(np.ascontiguousarray(parents_flat)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_tree_pack(path: Path, sites: list[dict]) -> list[TreeSample]:
    """Loads a tensor-only tree pack written by ``save_tree_pack``."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    curves_flat = payload["curves_flat"].numpy()
    curve_lens = payload["curve_lens"].numpy().tolist()
    tree_num_curves = payload["tree_num_curves"].numpy().tolist()
    parents_flat = payload["parents_flat"].numpy().tolist()

    # Validate row correspondence before rebuilding topology.
    if len(tree_num_curves) != len(sites):
        raise ValueError(f"{path}: tree and patch counts differ")
    if "voxel_zyx" in payload and payload["voxel_zyx"].tolist() != [s["voxel_zyx"] for s in sites]:
        raise ValueError(f"{path}: tree and patch coordinates differ")
    if not (sum(tree_num_curves) == len(curve_lens) == len(parents_flat)) or sum(curve_lens) != len(
        curves_flat
    ):
        raise ValueError(f"{path}: corrupt curve or topology offsets")

    # Reconstruct each parent-first tree in the original patch order.
    trees: list[TreeSample] = []
    curve_cursor = 0
    row_cursor = 0
    for n_curves in tree_num_curves:
        curves: list[np.ndarray] = []
        topo_edges: list[tuple[int, int]] = []
        for k in range(n_curves):
            length = curve_lens[curve_cursor]
            curves.append(curves_flat[row_cursor : row_cursor + length])
            topo_edges.append((int(parents_flat[curve_cursor]), k + 1))
            row_cursor += length
            curve_cursor += 1
        trees.append(build_tree_sample(curves, topo_edges))
    return trees


@dataclass
class Pack:
    """One aligned site index, with only the requested modalities opened."""

    sites: list[dict]
    window_shape: tuple[int, int, int]
    patch_shape: tuple[int, int, int]
    data: np.memmap | None
    trees: list[TreeSample] | None

    @classmethod
    def open(cls, root: Path, name: str, model: str, depth: int) -> "Pack":
        index = json.loads((root / f"{name}.json").read_text())
        sites = index["sites"]
        if index["name"] != name or not sites or len(sites) != index["num_sites"]:
            raise ValueError(f"{name}: empty or inconsistent site index")
        window = tuple(index["window_shape"])
        shape = tuple(index["patch_shape"])
        if len(shape) != 3 or any(a < b for a, b in zip(window, shape, strict=True)):
            raise ValueError(f"{name}: invalid window or crop")

        # Keep compressed bytes on disk, not in GPU memory.
        data = None
        if model != "arborist":
            data = np.memmap(root / f"{name}.bin", mode="r", dtype=np.uint8)
            if len(data) != index["total_bytes"]:
                raise ValueError(f"{name}: truncated or stale patch file")
        trees = None
        if model in ("arborist", "multimodal"):
            trees = load_tree_pack(tree_pack_path(root, name, depth), sites)
        return cls(sites, window, shape, data, trees)

    def raw_patch(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode the raw image and mask without choosing a training policy."""
        site = self.sites[i]
        offset = site["offset"]
        blob = self.data[offset : offset + site["nbytes"]]
        return decode_patch(blob, self.window_shape)
