"""Arborist morphology controls and the matching unimodal checkpoint format."""

from collections.abc import Mapping
from typing import Any

from arborist.models.arborist import ArboristEncoder
import torch
from torch import nn

# Five global layers, or three global layers after two local subtree layers.
ARBORIST_ARMS = {"flat5": ("flat", 5), "subtree": ("subtree", 3)}


def arborist_kwargs_for_arm(arm: str, overrides: Mapping[str, Any] | None = None) -> dict:
    """Share exactly the same encoder settings between pretraining and fusion."""
    if arm not in ARBORIST_ARMS:
        raise ValueError(f"Unknown Arborist arm: {arm!r}")
    pooling, layers = ARBORIST_ARMS[arm]
    return {
        "curve_latent_dim": 64,
        "curve_nodes_per_token": 5,
        "curve_d_token": 64,
        "curve_d_ff": 128,
        "curve_n_layers": 4,
        "graph_d_ff": 128,
        "graph_n_local_layers": 2,
        "graph_pooling": pooling,
        "graph_n_layers": layers,
        **(overrides or {}),
    }


class ArboristClassifier(nn.Module):
    """Morphology-only control with the same linear readout used for fusion."""

    def __init__(self, arborist: dict):
        super().__init__()
        self.encoder = ArboristEncoder(**arborist)
        self.head = nn.Linear(self.encoder.embed_dim, 1)
        self.config = {"model_type": "GraphOnly", "arborist": self.encoder.config}

    def forward(self, trees):
        return self.head(self.encoder(trees))


def _encoder_key(key: str) -> str:
    """Map older PyTorch TransformerEncoder weights to packed Arborist layers."""
    key = key.removeprefix("encoder.")
    if key.startswith("arborist.curve_encoder.transformer.layers."):
        key = key.replace(".transformer.layers.", ".layers.")
        key = key.replace(".self_attn.", ".attn.")
        key = key.replace(".linear1.", ".ff.0.").replace(".linear2.", ".ff.3.")
    return key.replace(".attn.in_proj_", ".attn.qkv.")


def load_arborist_weights(
    encoder: ArboristEncoder, head: nn.Linear, state: Mapping[str, torch.Tensor]
) -> None:
    """Load a pretrained classifier into the two modules used by fusion."""
    encoder_state, head_state = {}, {}
    for key, value in state.items():
        if key.startswith("head."):
            head_state[key.removeprefix("head.")] = value
        else:
            key = _encoder_key(key)
            # Root-only readout does not construct the old curve broadcast layers.
            if not key.startswith("arborist.graph_transformer.broadcast."):
                encoder_state[key] = value
    encoder.load_state_dict(encoder_state)
    head.load_state_dict(head_state)
