"""Prepare aligned site patches and rooted graphs from external SWCs and images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

from neuron_proofreader.configs import GraphConfig, ImageConfig
from neuron_proofreader.fragments_graph import FragmentsGraph
from neuron_proofreader.machine_learning.image_dataloader import DetectionPatchLoader
from neuron_proofreader.merge_proofreading.brain_dataset import BrainDataset
from neuron_proofreader.merge_proofreading.merge_packs import (
    graph_pack_path,
    save_graph_pack,
    write_patch_pack,
)
from neuron_proofreader.utils.graph_util import subgraph_to_tree_sample

from .benchmark_it2 import benchmark_sites
from .experiment import BENCHMARK, TEST, TRAIN, VAL

PATCH_SHAPE = (96, 96, 96)
TRAIN_WINDOW = (106, 106, 106)  # Allow a five-voxel shift in either direction.


def _load_curated_brain(brain: str, directory: Path) -> BrainDataset:
    """Snap annotations to the fragment graph and freeze the negative pool."""
    is_train = brain in TRAIN
    graph_config = GraphConfig(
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
        graph_config=graph_config,
        annotated_only=brain == "715345",
        random_nonmerge_site_prob=0,
        rebalance_classes=is_train,
        class_ratios=(1.0, 1.0),
    )

    # Freeze the same negative pool for all model variants.
    negatives_per_merge = 5 if is_train else 4
    dataset.freeze_nonmerge_sites(negatives_per_merge, seed=int(brain))
    return dataset


@dataclass
class Sites:
    """Keep a single ordered list of graph roots for both modalities."""

    graph: FragmentsGraph
    nodes: list[int]
    rows: list[dict]
    metadata: dict

    @classmethod
    def curated(cls, brain: str, directory: Path) -> "Sites":
        """List annotated merges first, then the fixed non-merge sites."""
        dataset = _load_curated_brain(brain, directory)
        nodes, rows = [], []
        for label, sites in [(1, dataset.merge_sites), (0, dataset.nonmerge_sites)]:
            for site in sites.itertuples(index=False):
                nodes.append(int(site.node))
                rows.append(
                    {
                        "label": label,
                        "is_annotated": site.filename != "random",
                        "xyz": list(map(float, site.xyz)),
                    }
                )

        if brain in TRAIN:
            split = "train"
        elif brain == VAL:
            split = "val"
        else:
            split = "test"
        return cls(dataset.graph, nodes, rows, {"split": split})

    def save(self, root: Path, name: str, img: str, depths: list[int]) -> None:
        """Read each patch once and reuse its center at every graph radius."""
        if not self.nodes:
            raise ValueError(f"{name}: no sites to stage")

        # Stream patches to disk without retaining the full brain in memory.
        window = TRAIN_WINDOW if name in TRAIN else PATCH_SHAPE
        config = ImageConfig(img_path=img, patch_shape=PATCH_SHAPE, mask_kernel_size=5)
        reader = DetectionPatchLoader(self.graph, config)
        patches = self.read_patches(reader, window)
        voxels = write_patch_pack(
            root, name, window, PATCH_SHAPE, self.rows, patches, self.metadata
        )

        # Finish one graph pack before allocating the next.
        for depth in depths:
            self._save_graphs(graph_pack_path(root, name, depth), depth, voxels)

    def read_patches(self, reader, shape):
        """Stream raw windows in site order with at most 16 reads outstanding."""
        read = partial(reader.read_raw_patch, shape=shape)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(self.nodes), 16):
                stop = start + 16
                yield from pool.map(read, self.nodes[start:stop])

    def _save_graphs(self, path: Path, depth: int, voxels: list[list[int]]) -> None:
        """Extract rooted graphs in the same order as the image patches."""
        graphs = [
            subgraph_to_tree_sample(self.graph.rooted_subgraph(node, depth), 0)
            for node in self.nodes
        ]
        save_graph_pack(path, graphs, voxels)


# --- Staging command ---
def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="JSON map of brain to directory and image"
    )
    parser.add_argument("--packs", required=True, type=Path)
    parser.add_argument("--depths", nargs="+", type=int, default=[256])
    parser.add_argument("--brains", nargs="+", choices=(*TRAIN, VAL, TEST, BENCHMARK))
    return parser


def stage_brain(name: str, directory: Path, img_path: str, packs: Path, depths: list[int]) -> None:
    """Stage one brain so its graph can be released before the next load."""
    print(f"Staging {name} at {depths} µm", flush=True)
    if name == BENCHMARK:
        sites = Sites(*benchmark_sites(directory))
    else:
        sites = Sites.curated(name, directory)
    sites.save(packs, name, img_path, depths)


def main(argv=None):
    parser = _argument_parser()
    args = parser.parse_args(argv)
    if min(args.depths) <= 0:
        parser.error("graph radii must be positive")

    manifest = json.loads(args.manifest.read_text())
    for name in args.brains or manifest:
        if name not in (*TRAIN, VAL, TEST, BENCHMARK):
            parser.error(f"Unknown pack {name}")
        spec = manifest[name]
        directory = args.manifest.parent / spec["directory"]
        stage_brain(name, directory, spec["image"], args.packs, args.depths)


if __name__ == "__main__":
    main()
