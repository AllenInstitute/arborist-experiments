"""Train one multimodal Arborist by default, or selected unimodal controls."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch
from neuron_proofreader.utils.ml_util import BinaryMetricAccumulator
from torch import nn

from .batches import batches, training_packs
from .models import ArboristClassifier, warm_start
from .multimodal import ARBORIST_ARMS, MultimodalResNetArborist, arborist_kwargs_for_arm
from .packs import TRAIN, VAL
from .vision_models import VISION_MODEL_TYPES, build_vision_model


@dataclass(frozen=True)
class Run:
    """One model and seed. Only morphology-dependent stages vary by radius."""

    model: str
    seed: int
    arm: str = "flat5"
    depth: int = 256

    @property
    def name(self) -> str:
        if self.model in VISION_MODEL_TYPES:
            return f"{self.model}_s{self.seed}"
        prefix = "resnet3d_" if self.model == "multimodal" else ""
        return f"{prefix}{self.arm}_d{self.depth}_s{self.seed}"

    @property
    def schedule(self) -> tuple[int, int]:
        """Maximum epochs and early stopping patience."""
        if self.model == "multimodal":
            return 60, 25
        return 120, 50 if self.model == "arborist" else 35

    def initialize(self, parents: list[Path], shape: tuple) -> nn.Module:
        if self.model == "multimodal":
            return warm_start(*parents, self.arm, seed=self.seed, depth=self.depth)
        if self.model == "arborist":
            return ArboristClassifier(arborist_kwargs_for_arm(self.arm))
        return build_vision_model(self.model, input_shape=(2, *shape))


def optimization(model, run: Run, epochs: int):
    """Use independent backbone and fusion rates during fine-tuning."""
    params = model.parameters()
    if run.model == "multimodal":
        params = [
            {"params": model.fusion_parameters()},
            {"params": model.backbone_parameters(), "lr": 1e-5},
        ]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    warmup = 5 if epochs > 5 else 0
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup, eta_min=0 if run.model == "arborist" else 1e-6
    )
    if not warmup:
        return optimizer, cosine
    linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
    return optimizer, torch.optim.lr_scheduler.SequentialLR(
        optimizer, [linear, cosine], milestones=[warmup]
    )


def autocast(device: str):
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype, enabled=device == "cuda")


def train_epoch(model, loader, optimizer, scaler, device, frozen: bool) -> float:
    """Train on fused BCE plus two auxiliary losses after unfreezing."""
    model.train()
    bce = nn.BCEWithLogitsLoss()
    total, count = 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            if isinstance(model, MultimodalResNetArborist):
                fused, vision, tree = model.forward_with_aux(*batch.inputs)
                loss = bce(fused, batch.labels)
                if not frozen:
                    loss = loss + 0.5 * (bce(vision, batch.labels) + bce(tree, batch.labels))
            else:
                loss = bce(model(*batch.inputs).float(), batch.labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(batch.labels)
        count += len(batch.labels)
    return total / count


@torch.inference_mode()
def validate(model, loader, device: str) -> dict:
    """Select on validation F1 at a 95% recall floor, never on IT2."""
    model.eval()
    metrics = BinaryMetricAccumulator()
    for batch in loader:
        with autocast(device):
            logits = model(*batch.inputs).float()
        scores = logits.sigmoid()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, batch.labels)
        metrics.update(scores >= 0.5, batch.labels, loss, scores=scores)
    result = metrics.compute(min_recall=0.95)
    return {
        "val_loss": result["loss"],
        "f1_at_recall": result["f1_at_recall"],
        "val_threshold_95": metrics.threshold_at_recall(0.95),
        "val_threshold_96": metrics.threshold_at_recall(0.96),
    }


def fit(
    run: Run,
    model: nn.Module,
    train,
    val,
    directory: Path,
    device: str,
    epochs: int,
    batch_size: int,
):
    optimizer, scheduler = optimization(model, run, epochs)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device == "cuda" and not torch.cuda.is_bf16_supported()
    )
    best, best_epoch = -1.0, -1
    multimodal = run.model == "multimodal"

    # Epoch -1 is the exact mean of the two pretrained logits.
    with (directory / "metrics.jsonl").open("w") as log:
        for epoch in range(-1 if multimodal else 0, epochs):
            row = {"epoch": epoch}
            if epoch >= 0:
                frozen = multimodal and epoch < 8
                if multimodal:
                    model.set_backbones_frozen(frozen)
                loader = batches(train, batch_size, run.seed + 1009 * epoch, device)
                row["train_loss"] = train_epoch(model, loader, optimizer, scaler, device, frozen)
                scheduler.step()

            # Save both thresholds from the same validation-selected epoch.
            row.update(validate(model, batches(val, 32, device=device), device))
            print(json.dumps(row), file=log, flush=True)
            score = row["f1_at_recall"]
            print(f"{run.name} epoch {epoch}: val F1@95={score:.4f}", flush=True)
            if score > best:
                best, best_epoch = score, epoch
                state = dict(
                    row, run=asdict(run), config=model.config, state_dict=model.state_dict()
                )
                torch.save(state, directory / "best.tmp")
                (directory / "best.tmp").replace(directory / "best.pth")
            if epoch - best_epoch >= run.schedule[1]:
                break
    return {"epoch": best_epoch, "f1_at_recall": best}


def train(run: Run, args, parents: list[Path]) -> Path:
    """Reuse completed stages only when their settings match."""
    directory = args.output / run.name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "best.pth"
    epochs = args.epochs or run.schedule[0]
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
    model = run.initialize(parents, training[0].patch_shape).to(device)
    settings.write_text(json.dumps(config, indent=2))
    summary = fit(run, model, training, validation, directory, device, epochs, args.batch_size)
    done.write_text(json.dumps(summary, indent=2))
    return path


def train_multimodal(run: Run, args) -> Path:
    """Train only the selected pair of encoders, then their residual fusion."""
    # Do not spend a full vision run discovering that a tree pack is missing.
    for brain in (*TRAIN, VAL):
        path = args.packs / f"{brain}_trees_d{run.depth}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
    vision = Run("resnet3d", run.seed)
    tree = Run("arborist", run.seed, run.arm, run.depth)
    parents = []
    for stage, root in [(vision, args.vision_root), (tree, args.arborist_root)]:
        path = root / stage.name / "best.pth" if root else train(stage, args, [])
        if not path.is_file():
            raise FileNotFoundError(path)
        parents.append(path)
    return train(run, args, parents)


def main(argv=None):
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
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.set_num_threads(1)
    for seed in args.seeds:
        run = Run(args.model, seed, args.arm, args.depth)
        if args.model == "multimodal":
            train_multimodal(run, args)
        else:
            train(run, args, [])


if __name__ == "__main__":
    main()
