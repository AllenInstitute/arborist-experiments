"""Train one multimodal Arborist by default, or selected unimodal controls."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch

from .batches import training_packs
from .models import warm_start
from .morphology import ARBORIST_ARMS, ArboristClassifier, arborist_kwargs_for_arm
from .packs import TRAIN, VAL, tree_pack_path
from .training import Run, fit
from .vision_models import VISION_MODEL_TYPES, build_vision_model


@dataclass(frozen=True)
class Pretrained:
    """The seed-matched checkpoints needed to start a fusion run."""

    vision: Path
    morphology: Path


def _initialize(run: Run, shape: tuple, pretrained: Pretrained | None):
    if pretrained is not None:
        return warm_start(
            pretrained.vision, pretrained.morphology, run.arm, seed=run.seed, depth=run.depth
        )
    if run.model == "arborist":
        return ArboristClassifier(arborist_kwargs_for_arm(run.arm))
    return build_vision_model(run.model, input_shape=(2, *shape))


def _run_config(run: Run, args, pretrained: Pretrained | None) -> dict:
    """Record only settings relevant to this stage for safe reuse."""
    parents = (pretrained.vision, pretrained.morphology) if pretrained else ()
    epochs = args.epochs or run.max_epochs
    config = {
        "model": run.model,
        "seed": run.seed,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "packs": str(args.packs.resolve()),
        "train": list(TRAIN),
        "validation": VAL,
        "pretrained": [str(p.resolve()) for p in parents],
    }
    if run.model not in VISION_MODEL_TYPES:
        config.update(arm=run.arm, depth=run.depth)
    return config


def train(run: Run, args, pretrained: Pretrained | None = None) -> Path:
    """Reuse a matching completed run or fit a single model."""
    directory = args.output / run.name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "best.pth"
    config = _run_config(run, args, pretrained)

    # Refuse to overwrite a different run.
    settings = directory / "run_config.json"
    if (path.exists() and not settings.exists()) or (
        settings.exists() and json.loads(settings.read_text()) != config
    ):
        raise ValueError(f"{directory}: settings missing or changed; choose a new output directory")
    done = directory / "done.json"
    if done.exists():
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f"Using completed {path}")
        return path

    # Seed before model construction, even when earlier stages were skipped.
    random.seed(run.seed)
    np.random.seed(run.seed)
    torch.manual_seed(run.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    training, validation = training_packs(args.packs, run.model, run.depth)
    model = _initialize(run, training[0].patch_shape, pretrained).to(device)
    settings.write_text(json.dumps(config, indent=2))
    summary = fit(
        run, model, training, validation, directory, device, config["epochs"], args.batch_size
    )
    done.write_text(json.dumps(summary, indent=2))
    return path


def _backbone(run: Run, root: Path | None, args) -> Path:
    """Use an explicit checkpoint root or train the missing backbone."""
    if root is None:
        return train(run, args)
    checkpoint = root / run.name / "best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def train_multimodal(run: Run, args) -> Path:
    """Train only the selected pair of encoders, then their residual fusion."""
    # Validate the requested radius before starting an expensive vision run.
    for brain in (*TRAIN, VAL):
        path = tree_pack_path(args.packs, brain, run.depth)
        if not path.is_file():
            raise FileNotFoundError(path)

    # Reuse the same vision run across all morphology arms and radii.
    vision = Run("resnet3d", run.seed)
    tree = Run("arborist", run.seed, run.arm, run.depth)
    pretrained = Pretrained(
        vision=_backbone(vision, args.vision_root, args),
        morphology=_backbone(tree, args.arborist_root, args),
    )
    return train(run, args, pretrained)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", type=Path, required=True, help="Staged patch and tree directory")
    parser.add_argument("--output", type=Path, required=True, help="Root for all training stages")
    parser.add_argument(
        "--model", default="multimodal", choices=("multimodal", "arborist", *VISION_MODEL_TYPES)
    )
    parser.add_argument("--arm", default="flat5", choices=tuple(ARBORIST_ARMS))
    parser.add_argument("--depth", default=256, type=int, help="Tree radius in microns")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--vision-root", type=Path, help="Existing resnet3d_s*/best.pth runs")
    parser.add_argument(
        "--arborist-root", type=Path, help="Existing <arm>_d<depth>_s*/best.pth runs"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--epochs", type=int, help="Override epoch limit for all newly trained stages"
    )
    args = parser.parse_args(argv)
    if args.depth <= 0 or args.batch_size < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error("depth, batch size and epochs must be positive")
    if args.model != "multimodal" and (args.vision_root or args.arborist_root):
        parser.error("pretrained roots are only used for multimodal training")
    return args


def main(argv=None):
    args = parse_args(argv)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.set_num_threads(1)
    for seed in args.seeds:
        run = Run(args.model, seed, args.arm, args.depth)
        if args.model == "multimodal":
            train_multimodal(run, args)
        else:
            train(run, args)


if __name__ == "__main__":
    main()
