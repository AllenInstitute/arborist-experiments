"""Offline regression tests for the merge detection experiment."""

import json
import random

from arborist.data.datasets import build_tree_sample
import numpy as np
import pytest
import torch

from neuron_proofreader.machine_learning.finetuning import load_detector
from neuron_proofreader.machine_learning.patch_transforms import (
    AdaptiveAsinh,
    IntensityAugmentation,
    PatchTransform,
)
from neuron_proofreader.merge_proofreading import merge_packs as packs
from neuron_proofreader.merge_proofreading.merge_sites import sample_packed_sites
from neuron_proofreader.models.morphology_models import ArboristClassifier
from neuron_proofreader.models.multimodal_arborist import MultimodalArborist
from neuron_proofreader.models.proofreading_models import MergeModel
from neuron_proofreader.models.vision_models import CNN3D, ResNet3D18
from neuron_proofreader.utils.ml_util import BinaryMetricAccumulator, TensorDict

from arborist_experiments.tasks.merge_detection import train
from arborist_experiments.tasks.merge_detection.experiment import TRAIN, VAL, Pretrained, Run
from arborist_experiments.tasks.merge_detection.it2 import align_neurons, evaluate_it2


def _trees():
    return [build_tree_sample([np.eye(3, dtype=np.float32) * n], [(0, 1)]) for n in (1, 2)]


def _stage(root, name):
    raw = np.arange(16**3, dtype=np.uint16).reshape((16,) * 3)
    voxels = [[1, 2, 3], [4, 5, 6]]
    sites = [{"label": 0}, {"label": 1}]
    patches = ((xyz, raw, raw % 2 == i) for i, xyz in enumerate(voxels))
    centers = packs.write_patch_pack(root, name, raw.shape, raw.shape, sites, patches)
    assert centers == voxels
    packs.save_tree_pack(packs.tree_pack_path(root, name, 256), _trees(), centers)


def test_adaptive_asinh_ignores_mask_and_zeros():
    raw = np.array([0, 2, 6, 10], dtype=np.uint16).reshape(1, 2, 2)
    transform = PatchTransform(raw.shape)
    a = transform(raw, np.zeros_like(raw))
    b = transform(raw, np.ones_like(raw))
    np.testing.assert_allclose(a[0], np.arcsinh((raw.astype(float) - 6) / (4 * 3.2)), rtol=1e-6)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(b[1], 1)


def test_spatial_augmentation_keeps_channels_aligned():
    # Disable photometric changes to isolate the sampled geometric view.
    no_noise = IntensityAugmentation(
        offset_jitter=0, scale_jitter=0, bias_field_max=0, noise_std_max=0, blur_prob=0
    )
    transform = PatchTransform((6, 8, 8), intensity=AdaptiveAsinh(no_noise))
    mask = np.random.default_rng(1).random((10, 12, 12)) < 0.25
    raw = np.where(mask, 20, 10).astype(np.uint16)
    img, transformed_mask = transform(raw, mask, np.random.default_rng(7))
    np.testing.assert_array_equal(img > 0, transformed_mask)
    np.testing.assert_array_equal(raw, np.where(mask, 20, 10))


def test_patch_augmentation_replays_from_seed_and_preserves_mask():
    raw = np.arange(12**3, dtype=np.uint16).reshape((12,) * 3)
    mask = np.ones_like(raw)
    transform = PatchTransform((8, 8, 8))
    patch = transform(raw, mask, np.random.default_rng(6))
    np.testing.assert_array_equal(patch, transform(raw, mask, np.random.default_rng(6)))
    assert np.count_nonzero(patch[0], axis=(1, 2)).min() > 0
    np.testing.assert_array_equal(patch[1], 1)
    np.testing.assert_array_equal(AdaptiveAsinh()(np.zeros_like(raw)), 0)


def test_raw_patches_are_read_only_views_and_graph_only_skips_them(tmp_path):
    _stage(tmp_path, "sample")
    pack = packs.MergePack.open(tmp_path, "sample", "image", 256)
    assert isinstance(pack.patches, np.memmap)
    assert not pack.patches.flags.writeable
    img, mask = pack.patches[0]
    assert np.shares_memory(img, pack.patches) and np.shares_memory(mask, pack.patches)
    assert img.dtype == np.uint16 and mask.dtype == np.bool_
    np.testing.assert_array_equal(img.ravel(), np.arange(16**3))
    np.testing.assert_array_equal(mask, img % 2 == 0)
    assert pack.trees is None

    del img, mask, pack
    (tmp_path / "sample.npy").unlink()
    graph = packs.MergePack.open(tmp_path, "sample", "graph", 256)
    assert graph.patches is None and len(graph.trees) == 2


def test_partial_patch_write_does_not_replace_an_existing_pack(tmp_path):
    _stage(tmp_path, "sample")
    img = np.zeros((16, 16, 16), dtype=np.uint16)
    sites = [{"label": 0}, {"label": 1}]
    with pytest.raises(ValueError):
        packs.write_patch_pack(
            tmp_path, "sample", img.shape, img.shape, sites, [([0, 0, 0], img, img)]
        )
    pack = packs.MergePack.open(tmp_path, "sample", "image_graph", 256)
    assert pack.patches[0]["img"].max() == 16**3 - 1


def test_packs_preserve_pairing_and_reject_swapped_sites(tmp_path):
    _stage(tmp_path, "sample")
    pack = packs.MergePack.open(tmp_path, "sample", "image_graph", 256)
    ((batch, labels),) = packs.PackedMergeLoader([pack], 2)
    assert tuple(batch["img"].shape) == (2, 2, 16, 16, 16)
    assert labels.tolist() == [[0], [1]]
    assert batch["img"][:, 1, 0, 0, 0].tolist() == [1, 0]
    assert [tree.curves[0][0, 0] for tree in batch["tree_sample"]] == [1, 2]

    path = tmp_path / "sample.json"
    index = json.loads(path.read_text())
    index["sites"].reverse()
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="coordinates differ"):
        packs.MergePack.open(tmp_path, "sample", "image_graph", 256)


def test_tree_bucketing_keeps_the_partial_batch_last(tmp_path, monkeypatch):
    for name in (*TRAIN, VAL):
        _stage(tmp_path, name)
    monkeypatch.setattr(packs, "random", random.Random(0))
    loader, _ = Run("arborist", 0).loaders(tmp_path, batch_size=4)
    assert [len(labels) for _, labels in loader] == [4, 4, 4, 2]


def test_balanced_negative_mix_and_per_brain_cap():
    sites = (
        [{"label": 1}] * 900 + [{"label": 0}] * 500 + [{"label": 0, "is_annotated": False}] * 500
    )
    chosen = sample_packed_sites(sites, np.random.default_rng(1), max_examples=1000)
    assert len(set(chosen)) == 1000
    assert (chosen < 900).sum() == 500
    assert (chosen >= 1400).sum() == 150


@pytest.mark.parametrize("arm", ["flat5", "subtree"])
def test_fusion_starts_at_mean_logit_and_freezes_batch_norm(tmp_path, arm):
    vision = ResNet3D18(channels=(4, 8, 16, 32), layers=(1, 1, 1, 1)).eval()
    run = Run("multimodal", seed=0, arm=arm)
    tree = ArboristClassifier(run.arborist_kwargs).eval()
    for name, model in [("vision", vision), ("tree", tree)]:
        torch.save({"state_dict": model.state_dict(), "config": model.config}, tmp_path / name)
    fusion = Pretrained(tmp_path / "vision", tmp_path / "tree").initialize(run).eval()
    img, trees = torch.randn(2, 2, 16, 16, 16), _trees()
    with torch.no_grad():
        expected = (vision(img) + tree(trees)) / 2
        torch.testing.assert_close(fusion(img, trees), expected)
    fusion.set_backbones_frozen(True)
    fusion.train()
    assert not fusion.encoder.vision.training and not fusion.encoder.arborist.training
    assert not any(p.requires_grad for p in fusion.backbone_parameters())
    assert all(p.requires_grad for p in fusion.fusion_parameters())
    fusion.set_backbones_frozen(False)
    fusion.train()
    assert all(p.requires_grad for p in fusion.parameters())


def test_fusion_accepts_another_proofreader_encoder(tmp_path):
    vision = CNN3D((2, 16, 16, 16), base_channels=4, depth=3, use_output_head=False)
    model = MergeModel(encoder=MultimodalArborist(vision)).eval()
    path = tmp_path / "fusion.pth"
    model.save(path)
    restored, _ = load_detector(path, vision_factory=CNN3D.from_config)
    proofreader = MergeModel.load(path).eval()
    img, trees = torch.randn(2, 2, 16, 16, 16), _trees()
    with torch.no_grad():
        expected = model(img, trees)
        torch.testing.assert_close(restored(img, trees), expected)
        torch.testing.assert_close(proofreader(TensorDict(img=img, tree_sample=trees)), expected)


def test_encoder_can_be_reused_without_the_merge_head(tmp_path):
    vision = CNN3D((2, 16, 16, 16), base_channels=4, depth=3, use_output_head=False)
    encoder = MultimodalArborist(vision).eval()
    model = MergeModel(encoder=encoder).eval()
    model.save(tmp_path / "model.pth")
    encoder.save(tmp_path / "encoder.pth")

    img, trees = torch.randn(2, 2, 16, 16, 16), _trees()
    with torch.no_grad():
        expected = encoder(img, trees)
        assert expected.fused.shape == (2, encoder.feature_dim)
        for name in ("model.pth", "encoder.pth"):
            restored = MultimodalArborist.load(tmp_path / name).eval()
            torch.testing.assert_close(restored(img, trees), expected)


def test_it2_realigns_existing_packs_by_fragment_and_position():
    rows = [{"swc_id": name, "xyz": [1, 2, 3]} for name in ("a", "b")]
    neurons = {"one": {"indices": [0], "gt_xyz": []}, "two": {"indices": [1, 0], "gt_xyz": []}}
    aligned = align_neurons(rows[::-1], rows, neurons)
    assert aligned["one"]["indices"] == [1]
    assert aligned["two"]["indices"] == [0, 1]
    with pytest.raises(ValueError, match="restage"):
        align_neurons(rows[:1], rows, neurons)


def test_it2_matches_per_neuron_and_suppresses_nearby_false_alarms():
    sites = [{"xyz": [i, 0, 0]} for i in (0, 12, 80, 88)]
    neurons = {
        "a": {"indices": [0, 1, 2, 3], "gt_xyz": [[0, 0, 0], [200, 0, 0]]},
        "b": {"indices": [0], "gt_xyz": []},
        "c": {"indices": [], "gt_xyz": [[1, 0, 0]]},
    }
    rows = evaluate_it2(sites, neurons, np.array([0.9, 0.8, 0.7, 0.6]), {"val95": 0.6})
    val = rows[0]
    assert (val["n_gt"], val["n_reach"], val["tp"], val["fp"], val["fn"]) == (3, 1, 1, 2, 2)
    assert val["recall"] == pytest.approx(1 / 3)
    assert val["reach_rec"] == 1
    assert val["roc_auc"] == pytest.approx(0.75)
    assert rows[1]["tag"] == "reach95"
    assert 0.899 <= rows[1]["thr"] <= 0.9


@pytest.mark.parametrize("floor", [0.0, -0.5, 1.1, float("nan")])
def test_reject_invalid_recall_floors(floor):
    with pytest.raises(SystemExit):
        train.parse_args(["--packs", "data", "--output", "out", "--enforced-recall", str(floor)])


def test_validation_cutoff_and_f1_use_the_same_operating_point():
    scores = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    labels = torch.tensor([1, 0, 0, 1, 1, 0])
    metrics = BinaryMetricAccumulator()
    metrics.update(scores >= 0.5, labels, torch.tensor(0.0), scores=scores)

    high_recall = metrics.compute(min_recall=0.95)
    assert high_recall["threshold"] == pytest.approx(0.5)
    assert high_recall["f1_at_recall"] == pytest.approx(0.75)
    high_precision = metrics.compute(min_precision=0.95)
    assert high_precision["threshold"] == pytest.approx(0.9)
    assert high_precision["f1_at_precision"] == pytest.approx(0.5)


def test_no_cutoff_when_precision_is_unattainable():
    scores = torch.tensor([0.9, 0.9, 0.2])
    metrics = BinaryMetricAccumulator()
    metrics.update(scores >= 0.5, torch.tensor([0, 1, 0]), torch.tensor(0.0), scores=scores)
    stats = metrics.compute(min_precision=0.95)
    assert stats["f1_at_precision"] == 0
    assert "threshold" not in stats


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
    batch = TensorDict(img=torch.randn(2, 2, 16, 16, 16), tree_sample=_trees())
    with torch.no_grad():
        logits = model(batch["img"], batch["tree_sample"])
        assert logits.shape == (2, 1)
        torch.testing.assert_close(proofreader(batch), logits)


@pytest.mark.parametrize("split", ["val", "test"])
def test_training_rejects_mislabeled_packs(tmp_path, split):
    _stage(tmp_path, TRAIN[0])
    path = tmp_path / f"{TRAIN[0]}.json"
    index = json.loads(path.read_text())
    index["metadata"]["split"] = split
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="not a train pack"):
        Run("multimodal", 0).loaders(tmp_path, 2)


@pytest.mark.parametrize("model", ["resnet3d", "arborist", "multimodal"])
def test_validation_is_ordered_and_repeatable(tmp_path, model):
    for brain in (*TRAIN, VAL):
        _stage(tmp_path, brain)
    _, validation = Run(model, 0).loaders(tmp_path, 2)
    for _ in range(2):
        ((inputs, labels),) = validation
        assert labels.tolist() == [[0], [1]]
        if model != "arborist":
            img = inputs["img"] if model == "multimodal" else inputs
            assert img[:, 1, 0, 0, 0].tolist() == [1, 0]
        if model != "resnet3d":
            trees = inputs["tree_sample"] if model == "multimodal" else inputs
            assert [tree.curves[0][0, 0] for tree in trees] == [1, 2]
