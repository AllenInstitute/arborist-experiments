import numpy as np
import torch

from arborist.data.datasets import build_tree_sample
from arborist_experiments.baselines.morphology.graphdino import (
    GraphAugmentations,
    GraphDINO,
    GraphDINOPretrainer,
    collate_graphs,
)
from arborist_experiments.utils import tree_util
from arborist_experiments.baselines.morphology.graphdino.graph import terminal_branch_nodes
from arborist_experiments.baselines.morphology.graphdino.pretrain import (
    learning_rate,
    pretrain,
)
from arborist_experiments.tasks.merge_detection.detectors import LearnedMergeDetector
from arborist_experiments.tasks.merge_detection.factory import GraphEncoderFactory
from arborist_experiments.tasks.merge_detection.registry import build_detector


def make_tree_sample(n_pts=30, seed=0):
    """Root curve that splits into two branches, one of which splits again."""
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(5):
        steps = rng.normal(0, 2, (n_pts, 3))
        steps[0] = 0
        curves.append(steps)
    return build_tree_sample(curves, [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)])


def is_tree(parents):
    return (
        parents[0] == -1
        and (parents[1:] < np.arange(1, len(parents))).all()
        and (parents[1:] >= 0).all()
    )


def n_branch_points(parents):
    return (np.bincount(parents[1:]) >= 2).sum()


def test_tree_graph_matches_endpoints():
    sample = make_tree_sample()
    xyz, parents = tree_util.tree_graph(sample)
    assert len(xyz) == 1 + 5 * 29
    assert is_tree(parents)
    leaves = np.setdiff1d(np.arange(len(parents)), parents)
    expected = sample.positions.distal_xyz[[2, 4, 5]]
    assert np.allclose(np.sort(xyz[leaves], axis=0), np.sort(expected, axis=0), atol=1e-4)


def test_subsample_keeps_branch_points():
    xyz, parents = tree_util.tree_graph(make_tree_sample())
    sub_xyz, sub_parents = tree_util.subsample(xyz, parents, 40, np.random.default_rng(0))
    assert len(sub_xyz) == len(sub_parents) == 40
    assert is_tree(sub_parents)
    assert n_branch_points(sub_parents) == 2
    assert np.allclose(sub_xyz[0], 0)
    assert (sub_xyz[:, None] == xyz[None]).all(axis=2).any(axis=1).all()
    assert tree_util.subsample(xyz, parents, len(parents) + 1, None)[1] is parents


def test_terminal_branch_nodes():
    parents = np.array([-1, 0, 1, 1, 3, 3, 5])
    assert sorted(terminal_branch_nodes(parents)) == [2, 4, 5, 6]


def test_laplacian_pe():
    parents = np.array([-1, 0, 1, 1, 3])
    adj = torch.from_numpy(tree_util.adjacency(parents))[None]
    assert torch.equal(adj[0].diagonal(), torch.ones(5))
    pe = tree_util.laplacian_pe(adj, 8)[0]
    assert pe.shape == (5, 8)
    assert torch.allclose(pe[:, 4:], torch.zeros(5, 4))
    assert torch.allclose(pe[:, :4].T @ pe[:, :4], torch.eye(4), atol=1e-5)


def test_augmentations():
    xyz, parents = tree_util.tree_graph(make_tree_sample())
    augment = GraphAugmentations(n_nodes=50, n_deleted_branches=2, seed=0)
    aug_xyz, aug_parents = augment(xyz, parents)
    assert len(aug_xyz) == len(aug_parents) == 50
    assert is_tree(aug_parents)

    cut_parents = augment.delete_branches(xyz, parents)[1]
    assert 50 <= len(cut_parents) < len(parents)
    assert n_branch_points(cut_parents) == 2
    uncut_parents = GraphAugmentations(n_nodes=len(parents)).delete_branches(xyz, parents)[1]
    assert np.array_equal(uncut_parents, parents)

    rigid = {
        "jitter_sigma": 0,
        "translation_sigma": 0,
        "n_deleted_branches": 0,
        "n_nodes": len(parents),
    }
    rot_xyz = GraphAugmentations(**rigid)(xyz, parents)[0]
    assert not np.allclose(rot_xyz, xyz, atol=1e-2)
    dists = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    assert np.allclose(np.linalg.norm(rot_xyz[:, None] - rot_xyz[None], axis=2), dists, atol=1e-3)
    assert np.allclose(GraphAugmentations(rotate=False, **rigid)(xyz, parents)[0], xyz)


def test_encoder_in_detector():
    samples = [make_tree_sample(seed=0), make_tree_sample(n_pts=10, seed=1)]
    encoder = GraphEncoderFactory.build("graphdino", n_layers=2, n_nodes=60)
    detector = LearnedMergeDetector(graph_encoder=encoder).eval()
    logits = detector(samples)
    assert logits.shape == (2, 1)
    torch.testing.assert_close(detector({"tree_sample": samples}), logits)
    # Padding must not change the embedding of a graph
    assert torch.allclose(logits[1:], detector(samples[1:]), atol=1e-5)
    assert torch.allclose(logits[:1], detector(samples[:1]), atol=1e-5)
    rebuilt = build_detector(detector.config)
    rebuilt.load_state_dict(detector.state_dict())
    assert torch.allclose(rebuilt.eval()(samples), logits)


def test_pretrainer_step():
    graphs = [tree_util.tree_graph(make_tree_sample(seed=i)) for i in range(4)]
    augment = GraphAugmentations(n_nodes=40, seed=0)
    views = [[augment(*g) for g in graphs] for _ in range(2)]
    pretrainer = GraphDINOPretrainer(GraphDINO(n_layers=2, n_nodes=40), out_dim=50)
    optimizer = torch.optim.Adam([p for p in pretrainer.parameters() if p.requires_grad], lr=1e-3)
    teacher_before = [p.clone() for p in pretrainer.teacher.parameters()]
    loss = pretrainer(*collate_graphs([*views[0], *views[1]], 32))
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in pretrainer.teacher.parameters())
    assert pretrainer.loss.center.abs().sum() > 0
    pretrainer.update_teacher()
    assert any(
        not torch.equal(a, b) for a, b in zip(teacher_before, pretrainer.teacher.parameters())
    )


def test_learning_rate():
    assert np.isclose(learning_rate(0, 1e-4, 100000), 1e-4 / 2000)
    assert np.isclose(learning_rate(1999, 1e-4, 100000), 1e-4)
    assert np.isclose(learning_rate(22000, 1e-4, 100000), 5e-5)


def test_pretrain(tmp_path):
    graphs = [tree_util.tree_graph(make_tree_sample(seed=i)) for i in range(6)]
    graphs.append(tree_util.tree_graph(make_tree_sample(n_pts=5)))
    encoder = GraphDINO(n_layers=2, n_nodes=40)
    before = encoder.cls_token.detach().clone()
    pretrain(
        encoder,
        graphs,
        tmp_path,
        max_iter=3,
        batch_size=4,
        num_workers=0,
        save_every=2,
        device="cpu",
        out_dim=50,
    )
    assert not torch.equal(before, encoder.cls_token)
    assert (tmp_path / "graphdino_pretrainer.pth").exists()
    loaded = GraphDINO.load(tmp_path / "graphdino_encoder.pth")
    assert loaded.config == encoder.config
    samples = [make_tree_sample(seed=0)]
    assert torch.allclose(loaded.eval()(samples), encoder.eval()(samples))
