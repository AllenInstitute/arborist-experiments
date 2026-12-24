"""Train a merge detector on staged data, defaulting to multimodal Arborist."""

import argparse
import json
from pathlib import Path
import random

from neuron_proofreader.machine_learning.finetuning import StagedTrainer
from neuron_proofreader.merge_proofreading.merge_packs import tree_pack_path
from neuron_proofreader.models.morphology_models import ArboristClassifier
from neuron_proofreader.models.vision_models import ResNet3D18
import numpy as np
import torch

from arborist_experiments.utils import tree_util
from arborist_experiments.baselines.morphology.graphdino.pretrain import (
    pretrain as pretrain_graphdino,
)
from arborist_experiments.baselines.morphology.morphvae.pretrain import (
    pretrain as pretrain_morphvae,
)

from .detectors import LearnedMergeDetector
from .experiment import (
    ARBORIST_ARMS,
    DEFAULT_SUBGRAPH_RADIUS,
    GRAPH_BASELINES,
    MODALITIES,
    TRAIN,
    VAL,
    Pretrained,
    Run,
)
from .factory import GraphEncoderFactory


def _initialize(run: Run, shape: tuple, pretrained: Pretrained | None):
    if pretrained is not None:
        return pretrained.initialize(run)
    if run.model == "resnet3d":
        return ResNet3D18(input_shape=(2, *shape))
    if run.model == "arborist":
        return ArboristClassifier(run.arborist_kwargs)

    # The descriptor grid spans the subgraph radius; the other encoders learn their features.
    if run.model == "tmd":
        encoder = GraphEncoderFactory.build("tmd", max_dist=run.subgraph_radius)
    else:
        encoder = GraphEncoderFactory.build(run.model)
    if run.model == "graphdino":
        encoder.rng = np.random.default_rng(run.seed)
    return LearnedMergeDetector(graph_encoder=encoder)


def _run_cfg(run: Run, args, pretrained: Pretrained | None) -> dict:
    """Record only settings relevant to this stage for safe reuse."""
    parents = (pretrained.vision_model_path, pretrained.graph_model_path) if pretrained else ()
    epochs = args.epochs or run.max_epochs
    cfg = {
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
        cfg.update(arm=run.arm, depth=run.subgraph_radius)
    return cfg


def _prepare_run(directory: Path, cfg: dict) -> bool:
    """Check for a completed run before writing settings for a new one."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "best.pth"
    settings = directory / "run_config.json"
    if (path.exists() and not settings.exists()) or (
        settings.exists() and json.loads(settings.read_text()) != cfg
    ):
        raise ValueError(f"{directory}: settings missing or changed; choose a new output directory")
    if (directory / "done.json").exists():
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f"Using completed {path}")
        return True
    settings.write_text(json.dumps(cfg, indent=2))
    return False


def _seed(seed: int) -> None:
    """Keep each training stage independent of earlier stages."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _pretrain_encoder(encoder, train_loader, directory: Path, args, seed: int) -> None:
    """Pretrain on the training trees before balanced sampling."""
    trees = (tree for pack in train_loader.packs for tree in pack.trees)
    if args.pretrain_steps:
        graphs = [tree_util.tree_graph(tree) for tree in trees]
        pretrain_graphdino(encoder, graphs, directory, max_iter=args.pretrain_steps, seed=seed)
    else:
        pretrain_morphvae(encoder, trees, directory, n_epochs=args.pretrain_epochs)


def train(run: Run, args, pretrained: Pretrained | None = None) -> Path:
    """Reuse a matching completed run or fit a single model."""
    directory = args.output / run.name
    cfg = _run_cfg(run, args, pretrained)
    if _prepare_run(directory, cfg):
        return directory / "best.pth"

    # Only the training loader supplies trees to the self-supervised stage.
    _seed(run.seed)
    train_loader, val_loader = run.loaders(args.packs, args.batch_size)
    model = _initialize(run, train_loader.packs[0].patch_shape, pretrained)
    if args.pretrain_steps or args.pretrain_epochs:
        _pretrain_encoder(model.graph_encoder, train_loader, directory, args, run.seed)
        _seed(run.seed)

    # Train this stage using the benchmark's validation recall floor.
    trainer = StagedTrainer(
        model,
        directory,
        epochs=cfg["epochs"],
        patience=run.patience,
        device="cuda" if torch.cuda.is_available() else "cpu",
        freeze_epochs=8 if pretrained else 0,
        enforced_recall=args.enforced_recall,
    )
    summary = trainer.run(train_loader, val_loader, run_metadata=run.to_metadata())
    (directory / "done.json").write_text(json.dumps(summary, indent=2))
    return directory / "best.pth"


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
        path = tree_pack_path(args.packs, brain, run.subgraph_radius)
        if not path.is_file():
            raise FileNotFoundError(path)

    # Reuse the same vision run across all graph arms and radii.
    vision_run = Run("resnet3d", run.seed)
    graph_run = Run("arborist", run.seed, run.arm, run.subgraph_radius)
    pretrained = Pretrained(
        vision_model_path=_backbone(vision_run, args.vision_root, args),
        graph_model_path=_backbone(graph_run, args.arborist_root, args),
    )
    return train(run, args, pretrained)


def _select_arm(args, parser: argparse.ArgumentParser) -> str:
    """Keep pretrained and supervised-only runs separate in paths and reports."""
    if args.arm and args.model not in ("arborist", "multimodal"):
        parser.error("--arm is only used by Arborist models")
    if args.pretrain_steps is not None:
        if args.model != "graphdino" or args.pretrain_steps < 1:
            parser.error("--pretrain-steps requires graphdino and a positive step count")
        return f"steps{args.pretrain_steps}"
    if args.pretrain_epochs is not None:
        if args.model != "morphvae" or args.pretrain_epochs < 1:
            parser.error("--pretrain-epochs requires morphvae and a positive epoch count")
        return f"epochs{args.pretrain_epochs}"
    return "-" if args.model in GRAPH_BASELINES else args.arm or "flat5"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", type=Path, required=True, help="Staged patch and tree directory")
    parser.add_argument("--output", type=Path, required=True, help="Root for all training stages")
    parser.add_argument("--model", default="multimodal", choices=tuple(MODALITIES))
    parser.add_argument(
        "--arm", choices=tuple(ARBORIST_ARMS), help="Arborist variant (default: flat5)"
    )
    parser.add_argument(
        "--subgraph-radius",
        "--depth",
        type=int,
        default=DEFAULT_SUBGRAPH_RADIUS,
        help="Subgraph path length in µm (default: %(default)s)",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--vision-root", type=Path, help="Existing resnet3d_s*/best.pth runs")
    parser.add_argument(
        "--arborist-root", type=Path, help="Existing <arm>_d<radius>_s*/best.pth runs"
    )
    pretraining = parser.add_mutually_exclusive_group()
    pretraining.add_argument("--pretrain-steps", type=int, help="GraphDINO self-distillation steps")
    pretraining.add_argument("--pretrain-epochs", type=int, help="MorphVAE reconstruction epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Supervised batch size")
    parser.add_argument(
        "--enforced-recall",
        type=float,
        default=0.95,
        help="Minimum validation recall for checkpoint selection (default: %(default)s)",
    )
    parser.add_argument("--epochs", type=int, help="Override epoch limit for all supervised stages")
    args = parser.parse_args(argv)
    if (
        args.subgraph_radius <= 0
        or args.batch_size < 1
        or (args.epochs is not None and args.epochs < 1)
    ):
        parser.error("subgraph radius, batch size and epochs must be positive")
    args.arm = _select_arm(args, parser)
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
        run = Run(args.model, seed, args.arm, args.subgraph_radius)
        if args.model == "multimodal":
            train_multimodal(run, args)
        else:
            train(run, args)


if __name__ == "__main__":
    main()
