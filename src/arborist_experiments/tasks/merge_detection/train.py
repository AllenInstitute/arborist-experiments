"""Train a merge detector on staged data, defaulting to multimodal Arborist."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

from neuron_proofreader.machine_learning.finetuning import StagedTrainer
from neuron_proofreader.merge_proofreading.merge_packs import tree_pack_path
from neuron_proofreader.models.morphology_models import ArboristClassifier
from neuron_proofreader.models.vision_models import ResNet3D18
import numpy as np
import torch

from .detectors import LearnedMergeDetector
from .experiment import ARBORIST_ARMS, GRAPH_BASELINES, MODALITIES, TRAIN, VAL, Pretrained, Run
from .factory import GraphEncoderFactory


def _initialize(run: Run, shape: tuple, pretrained: Pretrained | None):
    if pretrained is not None:
        return pretrained.initialize(run)
    if run.model == "resnet3d":
        return ResNet3D18(input_shape=(2, *shape))
    if run.model == "arborist":
        return ArboristClassifier(run.arborist_kwargs)

    # The descriptor grid spans the graph radius; the other encoders learn their features.
    if run.model == "tmd":
        encoder = GraphEncoderFactory.build("tmd", max_dist=run.depth)
    else:
        encoder = GraphEncoderFactory.build(run.model)
    if run.model == "graphdino":
        encoder.rng = np.random.default_rng(run.seed)
    return LearnedMergeDetector(graph_encoder=encoder)


def _run_config(run: Run, args, pretrained: Pretrained | None) -> dict:
    """Record only settings relevant to this stage for safe reuse."""
    parents = (pretrained.vision_model_path, pretrained.graph_model_path) if pretrained else ()
    epochs = args.epochs or run.max_epochs
    config = {
        "model": run.model,
        "seed": run.seed,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "enforced_recall": args.enforced_recall,
        "packs": str(args.packs.resolve()),
        "train": list(TRAIN),
        "validation": VAL,
        "pretrained": [str(p.resolve()) for p in parents],
    }
    if run.model != "resnet3d":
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
    train_loader, val_loader = run.loaders(args.packs, args.batch_size)
    model = _initialize(run, train_loader.packs[0].patch_shape, pretrained)
    settings.write_text(json.dumps(config, indent=2))

    # Train this stage using the benchmark's validation recall floor.
    trainer = StagedTrainer(
        model,
        directory,
        epochs=config["epochs"],
        patience=run.patience,
        device=device,
        freeze_epochs=8 if pretrained else 0,
        enforced_recall=args.enforced_recall,
    )
    summary = trainer.run(train_loader, val_loader, run_metadata=asdict(run))
    done.write_text(json.dumps(summary, indent=2))
    return path


def _backbone(run: Run, root: Path | None, args) -> Path:
    """Use an explicit checkpoint root or train the missing backbone."""
    if root is None:
        return train(run, args)
    ckpt_path = root / run.name / "best.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    return ckpt_path


def train_multimodal(run: Run, args) -> Path:
    """Train only the selected pair of encoders, then their residual fusion."""
    # Validate the requested radius before starting an expensive vision run.
    for brain in (*TRAIN, VAL):
        path = tree_pack_path(args.packs, brain, run.depth)
        if not path.is_file():
            raise FileNotFoundError(path)

    # Reuse the same vision run across all graph arms and radii.
    vision_run = Run("resnet3d", run.seed)
    graph_run = Run("arborist", run.seed, run.arm, run.depth)
    pretrained = Pretrained(
        vision_model_path=_backbone(vision_run, args.vision_root, args),
        graph_model_path=_backbone(graph_run, args.arborist_root, args),
    )
    return train(run, args, pretrained)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", type=Path, required=True, help="Staged patch and tree directory")
    parser.add_argument("--output", type=Path, required=True, help="Root for all training stages")
    parser.add_argument("--model", default="multimodal", choices=tuple(MODALITIES))
    parser.add_argument(
        "--arm", choices=tuple(ARBORIST_ARMS), help="Arborist variant (default: flat5)"
    )
    parser.add_argument("--depth", default=256, type=int, help="Graph radius in microns")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--vision-root", type=Path, help="Existing resnet3d_s*/best.pth runs")
    parser.add_argument(
        "--arborist-root", type=Path, help="Existing <arm>_d<depth>_s*/best.pth runs"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--enforced-recall",
        type=float,
        default=0.95,
        help="Minimum validation recall for checkpoint selection (default: %(default)s)",
    )
    parser.add_argument(
        "--epochs", type=int, help="Override epoch limit for all newly trained stages"
    )
    args = parser.parse_args(argv)
    if args.depth <= 0 or args.batch_size < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error("depth, batch size and epochs must be positive")
    if args.arm and args.model not in ("arborist", "multimodal"):
        parser.error("--arm is only used by Arborist models")
    args.arm = "-" if args.model in GRAPH_BASELINES else args.arm or "flat5"
    if not 0 < args.enforced_recall <= 1:
        parser.error("--enforced-recall must be in (0, 1]")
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
