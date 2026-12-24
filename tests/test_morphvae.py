import numpy as np
import torch

from arborist.data.datasets import build_tree_sample
from arborist_experiments.baselines.morphology.morphvae import MorphVAE, sample_vmf, walks
from arborist_experiments.baselines.morphology.morphvae.pretrain import pretrain
from arborist_experiments.tasks.merge_detection.detectors import LearnedMergeDetector
from arborist_experiments.tasks.merge_detection.factory import GraphEncoderFactory
from arborist_experiments.tasks.merge_detection.registry import build_detector


def make_tree_sample(n_pts=10, seed=0):
    """Root curve that splits into two branches, one of which splits again."""
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(5):
        steps = rng.normal(0, 5, (n_pts, 3))
        steps[0] = 0
        curves.append(steps)
    return build_tree_sample(curves, [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)])


def test_walks_run_from_root_to_tips():
    sample = make_tree_sample()
    paths = walks(sample, 100)
    assert [len(p) for p in paths] == [19, 28, 28]
    assert all(np.allclose(p[0], 0) for p in paths)
    tips = np.stack([p[-1] for p in paths])
    assert np.allclose(tips, sample.positions.distal_xyz[[2, 4, 5]], atol=1e-4)
    assert np.allclose(paths[1][:19], paths[2][:19])
    assert [len(p) for p in walks(sample, 16)] == [16, 16, 16]
    assert len(walks(build_tree_sample([], []), 16)) == 1


def test_sample_vmf():
    mu = torch.nn.functional.normalize(torch.randn(2000, 32), dim=1)
    z = sample_vmf(mu, 500.0, n_samples=1)
    assert torch.allclose(z.norm(dim=1), torch.ones(2000), atol=1e-4)
    assert 0.96 < (z * mu).sum(dim=1).mean() < 0.98


def test_encoder_in_detector():
    samples = [make_tree_sample(seed=0), make_tree_sample(n_pts=4, seed=1)]
    encoder = GraphEncoderFactory.build("morphvae", hidden_dim=16)
    detector = LearnedMergeDetector(graph_encoder=encoder).eval()
    logits = detector(samples)
    assert logits.shape == (2, 1)
    # Batching must not change the embedding of a tree
    assert torch.allclose(logits[1:], detector(samples[1:]), atol=1e-5)
    rebuilt = build_detector(detector.config)
    rebuilt.load_state_dict(detector.state_dict())
    assert torch.allclose(rebuilt.eval()(samples), logits)
    assert encoder.train()(samples).shape == (2, 32)


def test_pretrain(tmp_path):
    samples = [make_tree_sample(seed=i) for i in range(8)]
    encoder = MorphVAE(hidden_dim=16)
    before = encoder.reconstruction_loss(samples, teacher_forcing=1.0).item()
    pretrain(encoder, samples, tmp_path, n_epochs=30, batch_size=4, device="cpu")
    assert encoder.reconstruction_loss(samples, teacher_forcing=1.0).item() < before
    loaded = MorphVAE.load(tmp_path / "morphvae_encoder.pth")
    assert loaded.config == encoder.config
    assert torch.allclose(loaded.eval()(samples), encoder.eval()(samples))
