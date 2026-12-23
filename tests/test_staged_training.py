"""Offline checks for staged merge and split training."""

from functools import partial
import json
from types import SimpleNamespace

from arborist.data.datasets import build_tree_sample
from neuron_proofreader.machine_learning.finetuning import StagedTrainer, load_detector, warm_start
from neuron_proofreader.merge_proofreading import merge_packs as packs
from neuron_proofreader.models.morphology_models import ArboristClassifier
from neuron_proofreader.models.proofreading_models import MergeModel, SplitModel
from neuron_proofreader.models.vision_models import ResNet3D18
from neuron_proofreader.split_proofreading.split_feature_extraction import HeteroGraphData
from neuron_proofreader.utils.ml_util import TensorDict
import numpy as np
import pytest
import torch

from arborist_experiments.tasks.merge_detection import train
from arborist_experiments.tasks.merge_detection.experiment import TRAIN, VAL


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


def _graphs():
    return [build_tree_sample([np.eye(3, dtype=np.float32) * n], [(0, 1)]) for n in (1, 2)]


def _stage(root, name):
    raw = np.arange(16**3, dtype=np.uint16).reshape((16,) * 3)
    voxels = [[1, 2, 3], [4, 5, 6]]
    sites = [{"label": 0}, {"label": 1}]
    patches = ((xyz, raw, raw % 2 == i) for i, xyz in enumerate(voxels))
    centers = packs.write_patch_pack(root, name, raw.shape, raw.shape, sites, patches)
    assert centers == voxels
    packs.save_graph_pack(packs.graph_pack_path(root, name, 256), _graphs(), centers)


@pytest.mark.parametrize("floor", [0.0, -0.5, 1.1, float("nan")])
def test_reject_invalid_recall_floors(floor):
    with pytest.raises(SystemExit):
        train.parse_args(["--packs", "data", "--output", "out", "--enforced-recall", str(floor)])


def test_one_command_pretrains_and_reloads_without_test_brain(tmp_path, monkeypatch):
    # A small ResNet keeps the full three-stage CPU test lightweight.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        train,
        "ResNet3D18",
        lambda input_shape: ResNet3D18(
            input_shape=input_shape, channels=(4, 8, 16, 32), layers=(1, 1, 1, 1)
        ),
    )
    for name in (*TRAIN, VAL):
        _stage(tmp_path, name)
    out = tmp_path / "runs"
    args = ["--packs", str(tmp_path), "--output", str(out), "--epochs", "1"]
    assert train.parse_args(args).enforced_recall == 0.95
    train.main([*args, "--enforced-recall", "0.96"])
    with pytest.raises(ValueError, match="settings missing or changed"):
        train.main(args)
    assert {d.name for d in out.iterdir()} == {
        "resnet3d_s0",
        "flat5_d256_s0",
        "resnet3d_flat5_d256_s0",
    }
    checkpoint = out / "resnet3d_flat5_d256_s0/best.pth"
    model, state = load_detector(checkpoint)
    for stage in out.iterdir():
        config = json.loads((stage / "run_config.json").read_text())
        metrics = [json.loads(line) for line in (stage / "metrics.jsonl").read_text().splitlines()]
        assert config["enforced_recall"] == 0.96
        assert all(row["enforced_recall"] == 0.96 for row in metrics)
    assert state["enforced_recall"] == 0.96
    assert 0 <= state["val_threshold"] <= 1
    assert not any(key.startswith("val_threshold_") for key in state)
    proofreader = MergeModel.load(checkpoint).eval()
    batch = TensorDict(img=torch.randn(2, 2, 16, 16, 16), graph=_graphs())
    with torch.no_grad():
        logits = model(batch["img"], batch["graph"])
        assert logits.shape == (2, 1)
        torch.testing.assert_close(proofreader(batch), logits)
