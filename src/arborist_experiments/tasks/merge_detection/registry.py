"""
Created on Mon November 24 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Rebuilds merge detectors from their configs. Graph encoders are recorded
by their factory name, the vision encoder by its kwargs, rule functions by
import path.
"""

import importlib

import torch

from neuron_proofreader.models.encoders import VisionEncoder

from .detectors import HeuristicMergeDetector, LearnedMergeDetector
from .factory import GraphEncoderFactory


def resolve(qualname):
    """
    Imports a class or function from its "module.name" path.

    Parameters
    ----------
    qualname : str
        Import path as recorded by the detectors' configs.

    Returns
    -------
    object
    """
    module, _, name = qualname.rpartition(".")
    # Older checkpoints store the detector's original import path.
    if module == "arborist_experiments.tasks.merge_proofreading.detectors":
        module = f"{__package__}.detectors"
    return getattr(importlib.import_module(module), name)


def build_graph_encoder(spec):
    """
    Instantiates a graph encoder from a config entry.

    Parameters
    ----------
    spec : dict or None
        {"type": factory name, "kwargs": constructor kwargs}, or None.

    Returns
    -------
    torch.nn.Module or None
    """
    return None if spec is None else GraphEncoderFactory.build(spec["type"], **spec["kwargs"])


def build_learned_detector(config: dict) -> LearnedMergeDetector:
    """Rebuild learned encoders without importing classes named in a checkpoint."""
    vision = config["vision_encoder"]
    return LearnedMergeDetector(
        graph_encoder=build_graph_encoder(config["graph_encoder"]),
        vision_encoder=None if vision is None else VisionEncoder(**vision),
        dropout=config["dropout"],
    )


def build_detector(config):
    """
    Instantiates an untrained detector from a config saved by ``save``.

    Parameters
    ----------
    config : dict
        A detector's ``config``.

    Returns
    -------
    MergeDetector
    """
    detector_cls = resolve(config["detector_type"])
    if detector_cls is LearnedMergeDetector:
        return build_learned_detector(config)
    if detector_cls is HeuristicMergeDetector:
        return HeuristicMergeDetector(
            resolve(config["rules"]), weights=config["weights"], **config["rule_kwargs"]
        )
    raise ValueError(f"Unknown detector type: {config['detector_type']!r}")


def load_detector(path, map_location=None):
    """
    Loads a detector and its weights from a checkpoint saved by ``save`` or
    a trainer.

    Parameters
    ----------
    path : str
        Path to .pth checkpoint file.
    map_location : str or torch.device, optional
        Device to map the weights to. Default is None.

    Returns
    -------
    MergeDetector
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_detector(ckpt["config"])
    state_dict = {k.removeprefix("_orig_mod."): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state_dict)
    return model
