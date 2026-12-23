"""Prepare aligned site patches and rooted graphs from external SWCs and images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

from neuron_proofreader.configs import GraphConfig, ImageConfig
from neuron_proofreader.machine_learning.image_dataloader import DetectionPatchLoader
from neuron_proofreader.merge_proofreading.brain_dataset import BrainDataset
from neuron_proofreader.merge_proofreading.merge_packs import (
    save_graph_pack,
    graph_pack_path,
    write_patch_pack,
)
from neuron_proofreader.utils.graph_util import subgraph_to_tree_sample

from .benchmark_it2 import benchmark_sites
from .experiment import BENCHMARK, TEST, TRAIN, VAL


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

    def read_patches(self, reader, shape):
        """Stream raw windows in site order with at most 16 reads outstanding."""
        read = partial(reader.read_raw_patch, shape=shape)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(self.nodes), 16):
                yield from pool.map(read, self.nodes[start : start + 16])

    def save(self, root: Path, name: str, img: str, depths: list[int]):
        if not self.nodes:
            raise ValueError(f"{name}: no sites to stage")
        shape = (96, 96, 96)
        window = (106, 106, 106) if name in TRAIN else shape
        config = ImageConfig(img_path=img, patch_shape=shape, mask_kernel_size=5)
        reader = DetectionPatchLoader(self.graph, config)
        voxels = write_patch_pack(
            root, name, window, shape, self.rows, self.read_patches(reader, window), self.metadata
        )

        # Reuse the centers from the image reads for every graph radius.
        for depth in depths:
            graphs = [
                subgraph_to_tree_sample(self.graph.rooted_subgraph(i, depth), 0) for i in self.nodes
            ]
            save_graph_pack(graph_pack_path(root, name, depth), graphs, voxels)
            del graphs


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
        parser.error("graph radii must be positive")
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
        sites.save(args.packs, name, spec["image"], args.depths)
        del sites


if __name__ == "__main__":
    main()
