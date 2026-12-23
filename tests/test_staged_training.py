"""Offline checks for using the same training schedule on split proposals."""

from functools import partial
import json
from types import SimpleNamespace

from arborist.data.datasets import build_tree_sample
from neuron_proofreader.machine_learning.finetuning import StagedTrainer, load_detector, warm_start
from neuron_proofreader.models.morphology_models import ArboristClassifier
from neuron_proofreader.models.proofreading_models import SplitModel
from neuron_proofreader.models.vision_models import ResNet3D18
from neuron_proofreader.split_proofreading.split_feature_extraction import HeteroGraphData
import numpy as np
import pytest
import torch


def _proposal_graph():
    proposals = list(map(frozenset, [(0, 2), (0, 3), (3, 4)]))
    edges = [(0, 1), (1, 2), (2, 3), (3, 5), (4, 5)]
    proposal_graph = SimpleNamespace(
        proposals=proposals,
        pg_edges=edges,
        gt_accepts={proposals[0]},
        pg_neighbors=lambda n: [b if a == n else a for a, b in edges if n in (a, b)],
    )
    rng = np.random.default_rng(0)
    patches = {p: rng.normal(size=(2, 16, 16, 16)).astype(np.float16) for p in proposals}
    graphs = {}
    for i, proposal in enumerate(proposals):
        graph = build_tree_sample([np.eye(3, dtype=np.float32)], [(0, 1)])
        graph.proposal_length = float(i + 1)
        graphs[proposal] = graph
    return HeteroGraphData(proposal_graph, patches, graphs)


def test_split_warm_start_and_precision_checkpoint(tmp_path):
    # Start with two classifiers, not a merge detector.
    vision = ResNet3D18((2, 16, 16, 16), channels=(4, 8, 16), layers=(1, 1, 1))
    graph_model = ArboristClassifier(dict(curve_latent_dim=16, graph_n_layers=1, curve_n_layers=1))
    split = warm_start(
        partial(SplitModel, gnn_hidden_dim=8, gnn_n_layers=2, split_heads=2),
        {"config": vision.config, "state_dict": vision.state_dict()},
        {"config": graph_model.config, "state_dict": graph_model.state_dict()},
    )
    torch.testing.assert_close(
        split.encoder.arborist.state_dict(), graph_model.encoder.state_dict()
    )
    torch.testing.assert_close(split.encoder.vision.stem.state_dict(), vision.stem.state_dict())

    # One in three proposals is correct, so this floor is always feasible.
    graph = _proposal_graph()
    inputs = graph.get_inputs()
    assert set(inputs) == {"img", "graph", "edge_index_dict", "n_branches"}
    assert inputs["tree_samples"] is inputs["graph"]  # Older split capsules.
    trainer = StagedTrainer(
        split,
        tmp_path,
        device="cpu",
        epochs=2,
        patience=2,
        freeze_epochs=1,
        enforced_precision=1 / 3,
    )
    summary = trainer.run([graph], [(graph.get_inputs(), graph.get_targets())])
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [0, 1]
    assert all(p.requires_grad for p in split.backbone_parameters())

    # The selected threshold and weights must belong to the same split epoch.
    restored, state = load_detector(tmp_path / "best.pth")
    assert isinstance(restored, SplitModel)
    assert state["enforced_precision"] == 1 / 3 and "enforced_recall" not in state
    assert state["val_threshold"] == rows[summary["epoch"]]["val_threshold"]
    with torch.inference_mode():
        selected = restored(graph.get_inputs()).sigmoid() >= state["val_threshold"]
    assert graph.get_targets()[selected].mean().item() >= state["enforced_precision"]


def test_no_checkpoint_for_unattainable_precision(tmp_path):
    # Tied scores make every nonempty selection exactly 50% precise.
    model = torch.nn.Linear(1, 1)
    loader = [(torch.ones(2, 1), torch.tensor([[1.0], [0.0]]))]
    trainer = StagedTrainer(
        model, tmp_path, device="cpu", epochs=2, patience=1, enforced_precision=0.99
    )
    with pytest.raises(RuntimeError, match="No validation cutoff"):
        trainer.run(loader, loader)
    assert not (tmp_path / "best.pth").exists()
