"""Prepare aligned site patches and rooted trees from external SWCs and images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
import json
from pathlib import Path

from neuron_proofreader.configs import GraphConfig, ImageConfig
from neuron_proofreader.fragments_graph import FragmentsGraph
from neuron_proofreader.machine_learning.image_dataloader import DetectionPatchLoader
from neuron_proofreader.merge_proofreading.brain_dataset import BrainDataset
from neuron_proofreader.merge_proofreading.merge_packs import (
    save_tree_pack,
    tree_pack_path,
    write_patch_pack,
)
from neuron_proofreader.utils.graph_util import subgraph_to_tree_sample

from .benchmark_it2 import benchmark_sites
from .experiment import BENCHMARK, DEFAULT_SUBGRAPH_RADIUS, TEST, TRAIN, VAL

SPLIT_BY_BRAIN = dict.fromkeys(TRAIN, "train") | {VAL: "val", TEST: "test"}
PACK_NAMES = (*SPLIT_BY_BRAIN, BENCHMARK)
PATCH_SHAPE = (96, 96, 96)
TRAIN_WINDOW = (106, 106, 106)  # Allow a five-voxel shift in either direction.


def _load_curated_brain(brain: str, directory: Path) -> BrainDataset:
    """Snap curated annotations to the fragment graph."""
    graph_cfg = GraphConfig(
        anisotropy=(0.748, 0.748, 1.0),
        min_cable_length=40,
        node_spacing=5,
        prune_depth=20,
        use_anisotropy=False,
    )
    return BrainDataset(
        brain,
        str(directory),
        str(directory / "fragments/world"),
        graph_cfg=graph_cfg,
        annotated_only=brain == "715345",
    )


@dataclass
class Sites:
    """Keep site data in graph-node order for both modalities.

    Each entry in data describes one node. Metadata describes the whole pack:
    the curated split or the IT2 neuron annotations and distance cutoff.
    """

    # Training resamples from this pool each epoch; evaluation uses every site.
    NEGATIVES_PER_MERGE: int = field(default=4, init=False)

    graph: FragmentsGraph
    nodes: list[int]
    data: list[dict]
    metadata: dict

    @classmethod
    def curated(cls, brain: str, directory: Path) -> "Sites":
        """List annotated merges first, then the fixed non-merge sites."""
        # Freeze the same negative pool for all model variants.
        dataset = _load_curated_brain(brain, directory)
        dataset.freeze_nonmerge_sites(cls.NEGATIVES_PER_MERGE, seed=int(brain))

        # Keep labels and coordinates in graph-node order.
        nodes, data = [], []
        for label, sites in [(1, dataset.merge_sites), (0, dataset.nonmerge_sites)]:
            for site in sites.itertuples(index=False):
                nodes.append(int(site.node))
                data.append(
                    {
                        "label": label,
                        "is_annotated": site.filename != "random",
                        "xyz": list(map(float, site.xyz)),
                    }
                )

        metadata = {"split": SPLIT_BY_BRAIN[brain]}
        return cls(dataset.graph, nodes, data, metadata)

    def save(self, root: Path, name: str, img: str, subgraph_radii: list[int]) -> None:
        """Read each patch once and reuse its center at every subgraph radius."""
        if not self.nodes:
            raise ValueError(f"{name}: no sites to stage")

        # Stream patches to disk without retaining the full brain in memory.
        window = TRAIN_WINDOW if name in TRAIN else PATCH_SHAPE
        img_cfg = ImageConfig(img_path=img, patch_shape=PATCH_SHAPE, mask_kernel_size=5)
        reader = DetectionPatchLoader(self.graph, img_cfg)
        patches = self.read_patches(reader, window)
        voxels = write_patch_pack(
            root, name, window, PATCH_SHAPE, self.data, patches, self.metadata
        )

        # Finish one tree pack before allocating the next.
        for subgraph_radius in subgraph_radii:
            path = tree_pack_path(root, name, subgraph_radius)
            self._save_trees(path, subgraph_radius, voxels)

    def read_patches(self, reader, shape):
        """Stream raw windows in site order with at most 16 reads outstanding."""
        read = partial(reader.read_raw_patch, shape=shape)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(self.nodes), 16):
                stop = start + 16
                yield from pool.map(read, self.nodes[start:stop])

    def _save_trees(self, path: Path, subgraph_radius: int, voxels: list[list[int]]) -> None:
        """Extract rooted trees in the same order as the image patches."""
        trees = [
            subgraph_to_tree_sample(self.graph.rooted_subgraph(node, subgraph_radius), 0)
            for node in self.nodes
        ]
        save_tree_pack(path, trees, voxels)


# --- Staging command ---
def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="JSON map of brain to directory and image"
    )
    parser.add_argument("--packs", required=True, type=Path)
    parser.add_argument(
        "--subgraph-radii",
        "--depths",
        nargs="+",
        type=int,
        default=[DEFAULT_SUBGRAPH_RADIUS],
        help="Subgraph path lengths to stage in µm (default: %(default)s)",
    )
    parser.add_argument("--brains", nargs="+", choices=PACK_NAMES)
    return parser


def stage_brain(
    name: str, directory: Path, img_path: str, packs: Path, subgraph_radii: list[int]
) -> None:
    """Stage one brain so its graph can be released before the next load."""
    print(f"Staging {name} at {subgraph_radii} µm", flush=True)
    if name == BENCHMARK:
        sites = Sites(*benchmark_sites(directory))
    else:
        sites = Sites.curated(name, directory)
    sites.save(packs, name, img_path, subgraph_radii)


def main(argv=None):
    parser = _argument_parser()
    args = parser.parse_args(argv)
    if min(args.subgraph_radii) <= 0:
        parser.error("subgraph radii must be positive")

    manifest = json.loads(args.manifest.read_text())
    for name in args.brains or manifest:
        if name not in PACK_NAMES:
            parser.error(f"Unknown pack {name}")
        spec = manifest[name]
        directory = args.manifest.parent / spec["directory"]
        stage_brain(name, directory, spec["image"], args.packs, args.subgraph_radii)


if __name__ == "__main__":
    main()
