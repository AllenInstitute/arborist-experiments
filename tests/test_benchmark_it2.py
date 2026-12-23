"""Offline matching and alignment checks for the sparse IT2 benchmark."""

import numpy as np
import pytest

from arborist_experiments.tasks.merge_detection.benchmark_it2 import align_neurons, evaluate_it2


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
