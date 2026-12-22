"""Prepare aligned site patches and rooted trees from external SWCs and images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import tensorstore as ts
from neuron_proofreader.configs import GraphConfig, ImageConfig
from neuron_proofreader.machine_learning.image_dataloader import (
    DetectionPatchLoader,
    TensorStoreImage,
)
from neuron_proofreader.merge_proofreading.merge_datamodules import BrainDataset
from neuron_proofreader.utils.graph_util import subgraph_to_tree_sample

from .it2 import benchmark_sites
from .packs import (
    BENCHMARK,
    TRAIN,
    VAL,
    TEST,
    encode_patch,
    save_tree_pack,
    tree_pack_path,
    write_patch_pack,
)


class LocalZarr(TensorStoreImage):
    """Use the same centered, zero-padded reads as the cloud volume reader."""

    def __init__(self, path: str):
        self.img_path = path
        self.img = ts.open(
            {"driver": "zarr", "kvstore": {"driver": "file", "path": path}},
            context=self.context,
            read=True,
        ).result()
        while self.img.ndim < 5:
            self.img = self.img[ts.newaxis, ...]


class StagingReader(DetectionPatchLoader):
    """Reuse the production skeleton mask, with local or cloud Zarr input."""

    def __init__(self, graph, image: str):
        config = ImageConfig(img_path=image, patch_shape=(96, 96, 96), mask_kernel_size=5)
        if image.startswith(("gs://", "s3://")):
            super().__init__(graph, config)
        else:
            self.graph = graph
            self.config = config
            self.img = LocalZarr(image)


@dataclass
class Sites:
    """Keep a single ordered list of graph roots for both modalities."""

    graph: object
    nodes: list[int]
    rows: list[dict]
    metadata: dict

    @classmethod
    def curated(cls, brain: str, directory: Path) -> "Sites":
        training = brain in TRAIN
        config = GraphConfig(
            anisotropy=(0.748, 0.748, 1.0),
            min_cable_length=40,
            node_spacing=5,
            prune_depth=20,
            use_anisotropy=False,
        )
        dataset = BrainDataset(
            brain,
            str(directory),
            str(directory / "fragments/world"),
            graph_config=config,
            annotated_only=brain == "715345",
            random_nonmerge_site_prob=0,
            rebalance_classes=training,
            class_ratios=(1.0, 1.0),
        )
        dataset.freeze_nonmerge_sites(5 if training else 4, seed=int(brain))
        nodes, rows = [], []
        for label, frame in [(1, dataset.merge_sites), (0, dataset.nonmerge_sites)]:
            for row in frame.itertuples(index=False):
                nodes.append(int(row.node))
                rows.append(
                    {
                        "label": label,
                        "is_annotated": row.filename != "random",
                        "xyz": list(map(float, row.xyz)),
                    }
                )
        split = "train" if training else ("val" if brain == VAL else "test")
        return cls(dataset.graph, nodes, rows, {"split": split})

    def records(self, reader, shape):
        """Read raw intensity, not the proofreader's percentile-normalized patch."""

        def extract(item):
            node, row = item
            voxel = self.graph.node_voxel(node)
            raw = reader.img.read(voxel, shape)
            mask = reader.create_mask(voxel, shape, node)
            return {**row, "voxel_zyx": list(map(int, voxel))}, encode_patch(raw, mask)

        # Bound decoded patch memory independently of the number of sites.
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(self.nodes), 16):
                block = slice(start, start + 16)
                yield from pool.map(extract, zip(self.nodes[block], self.rows[block], strict=True))

    def save(self, root: Path, name: str, image: str, depths: list[int]):
        if not self.nodes:
            raise ValueError(f"{name}: no sites to stage")
        shape = (96, 96, 96)
        window = (106, 106, 106) if name in TRAIN else shape
        reader = StagingReader(self.graph, image)
        write_patch_pack(root, name, window, shape, self.records(reader, window), self.metadata)

        # Each tree starts at the very same node as its image. No second snap.
        voxels = [self.graph.node_voxel(i) for i in self.nodes]
        for depth in depths:
            trees = [
                subgraph_to_tree_sample(self.graph.rooted_subgraph(i, depth), 0) for i in self.nodes
            ]
            save_tree_pack(tree_pack_path(root, name, depth), trees, voxels)
            del trees


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="JSON map of brain to directory and image"
    )
    parser.add_argument("--packs", required=True, type=Path)
    parser.add_argument("--depths", nargs="+", type=int, default=[256])
    parser.add_argument("--brains", nargs="+", choices=(*TRAIN, VAL, TEST, BENCHMARK))
    args = parser.parse_args(argv)
    if min(args.depths) <= 0:
        parser.error("tree radii must be positive")
    manifest = json.loads(args.manifest.read_text())
    for name in args.brains or manifest:
        if name not in (*TRAIN, VAL, TEST, BENCHMARK):
            parser.error(f"Unknown pack {name}")
        spec = manifest[name]
        directory = args.manifest.parent / spec["directory"]
        print(f"Staging {name} at {args.depths} µm", flush=True)
        if name == BENCHMARK:
            sites = Sites(*benchmark_sites(directory))
        else:
            sites = Sites.curated(name, directory)
        image = spec["image"]
        if not image.startswith(("s3://", "gs://")):
            image = str((args.manifest.parent / image).resolve())
        sites.save(args.packs, name, image, args.depths)
        del sites


if __name__ == "__main__":
    main()
