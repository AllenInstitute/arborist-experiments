"""Optimization, staged unfreezing and validation-only checkpoint selection."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
import json

from neuron_proofreader.utils.ml_util import BinaryMetricAccumulator, inference_autocast
import torch
from torch import nn

from .batches import Batch, batches
from .multimodal import MultimodalResNetArborist
from .vision_models import VISION_MODEL_TYPES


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
    def max_epochs(self) -> int:
        return 60 if self.model == "multimodal" else 120

    @property
    def patience(self) -> int:
        return {"multimodal": 25, "arborist": 50}.get(self.model, 35)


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
    """Use the proofreader's mixed precision policy on CUDA only."""
    return inference_autocast() if device == "cuda" else nullcontext()


def training_loss(model: nn.Module, batch: Batch, frozen: bool) -> torch.Tensor:
    """Use auxiliary branch losses only while fine-tuning both backbones."""
    bce = nn.functional.binary_cross_entropy_with_logits
    if not isinstance(model, MultimodalResNetArborist):
        return bce(model(*batch.inputs).float(), batch.labels)

    fused, vision, tree = model.forward_with_aux(*batch.inputs)
    loss = bce(fused, batch.labels)
    if not frozen:
        loss = loss + 0.5 * (bce(vision, batch.labels) + bce(tree, batch.labels))
    return loss


def train_epoch(model, loader, optimizer, scaler, device, frozen: bool) -> float:
    """Optimize once per batch and report the example-weighted epoch loss."""
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            loss = training_loss(model, batch, frozen)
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
    """Train a single stage and keep the best validation checkpoint."""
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
            if epoch - best_epoch >= run.patience:
                break
    return {"epoch": best_epoch, "f1_at_recall": best}
