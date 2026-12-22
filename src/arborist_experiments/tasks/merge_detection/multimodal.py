"""Residual fusion of an image embedding and Arborist morphology."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from arborist.models.arborist import ArboristEncoder
import torch
from torch import nn

from .morphology import arborist_kwargs_for_arm


class MultimodalArborist(nn.Module):
    """Combine two unimodal logits with a learned cross-modal correction.

    The supplied headless vision module maps an image batch to (B, feature_dim)
    and exposes feature_dim and a serializable config. It owns all image feature
    extraction. The two linear readouts and the residual fusion head live here.

    With pretrained readouts the initial prediction is exactly the mean logit:
    the last layer of the residual MLP starts at zero.
    """

    modality = "image_graph"

    def __init__(
        self,
        vision: nn.Module,
        dropout: float = 0.1,
        modality_dropout: float = 0.2,
        arborist_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        arb_cfg = dict(arborist_kwargs or arborist_kwargs_for_arm("flat5"))

        # Keep one readout per modality for initialization and auxiliary loss.
        self.vision = vision
        self.img_head = nn.Linear(self.vision.feature_dim, 1)
        self.arborist = ArboristEncoder(**arb_cfg)
        self.tree_head = nn.Linear(self.arborist.embed_dim, 1)

        # Matched-dimension projection and zero-init bilinear residual head
        embed_dim = self.arborist.embed_dim
        self.vision_proj = nn.Sequential(
            nn.LayerNorm(self.vision.feature_dim),
            nn.Linear(self.vision.feature_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_norm = nn.LayerNorm(embed_dim)
        self.tree_norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
        self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.fusion_head = nn.Sequential(
            nn.Linear(3 * embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * embed_dim, 1),
        )
        nn.init.zeros_(self.fusion_head[-1].weight)
        nn.init.zeros_(self.fusion_head[-1].bias)

        self.modality_dropout = float(modality_dropout)
        self._backbones_frozen = False
        self.config = {
            "model_type": "multimodal_arborist",
            "vision": dict(vision.config),
            "dropout": float(dropout),
            "modality_dropout": float(modality_dropout),
            "arborist_kwargs": dict(self.arborist.config),
        }

    def _backbone_modules(self) -> tuple[nn.Module, ...]:
        return (self.vision, self.arborist, self.img_head, self.tree_head)

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        """Yields parameters belonging to the unimodal encoders and heads."""
        for module in self._backbone_modules():
            yield from module.parameters()

    def fusion_parameters(self) -> Iterator[nn.Parameter]:
        """Yields parameters belonging to the cross-modal fusion layers."""
        backbone_ids = {id(p) for p in self.backbone_parameters()}
        for param in self.parameters():
            if id(param) not in backbone_ids:
                yield param

    def set_backbones_frozen(self, frozen: bool) -> None:
        """Freezes or unfreezes unimodal backbones while preserving BN eval."""
        self._backbones_frozen = frozen
        for module in self._backbone_modules():
            module.requires_grad_(not frozen)
        if frozen:
            self.vision.eval()
            self.arborist.eval()

    def train(self, mode: bool = True):
        """Keeps frozen encoders in eval mode so BatchNorm stats never drift."""
        super().train(mode)
        if self._backbones_frozen:
            self.vision.eval()
            self.arborist.eval()
        return self

    def _apply_modality_dropout(
        self, z_img: torch.Tensor, z_tree: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training or self.modality_dropout <= 0.0:
            return z_img, z_tree
        draw = torch.rand((z_img.shape[0], 1), device=z_img.device)
        half = 0.5 * self.modality_dropout
        keep_img = (draw >= half).to(z_img.dtype)
        keep_tree = ((draw < half) | (draw >= self.modality_dropout)).to(z_tree.dtype)
        return z_img * keep_img, z_tree * keep_tree

    def forward_with_aux(
        self, img: torch.Tensor, tree_samples: Sequence[Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(logit_fused, logit_img, logit_tree)`` of shape (B, 1)."""
        h_img = self.vision(img).float()
        with torch.amp.autocast("cuda", enabled=False):
            h_tree = self.arborist(tree_samples).float()
            img_in = h_img if self._backbones_frozen else self.drop(h_img)
            logit_img = self.img_head(img_in)
            logit_tree = self.tree_head(h_tree)

            # Learn a correction to the two unimodal logits.
            z_img = self.img_norm(self.vision_proj(h_img))
            z_tree = self.tree_norm(h_tree)
            z_img, z_tree = self._apply_modality_dropout(z_img, z_tree)
            fused = torch.cat([z_img, z_tree, z_img * z_tree], dim=1)
            delta = self.fusion_head(self.drop(fused))

            logit_fused = (
                self.fusion_weights[0] * logit_img + self.fusion_weights[1] * logit_tree + delta
            )
            return logit_fused, logit_img, logit_tree

    def forward(
        self, x: torch.Tensor | Mapping[str, Any], tree_samples: Sequence[Any] | None = None
    ) -> torch.Tensor:
        """Accepts ``(img, tree_samples)`` or a batch dict ``{"img", "tree_sample"}``."""
        if isinstance(x, Mapping):
            img, trees = x["img"], x["tree_sample"]
        else:
            if tree_samples is None:
                raise ValueError("tree_samples is required when x is an image tensor.")
            img, trees = x, tree_samples
        return self.forward_with_aux(img, trees)[0]
