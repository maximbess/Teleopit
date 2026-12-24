"""CPU tests independent of the mjlab registry."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_ascent_partial_reset(tmp_path):
    path = Path(__file__).parents[1] / "train_mimic/tasks/tracking/mdp/ascent_pairs.py"
    spec = importlib.util.spec_from_file_location("ascent_pairs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bank = [SimpleNamespace(name="a"), SimpleNamespace(name="b")]
    file = tmp_path / "pairs.npz"
    delta = np.zeros((1, 5, 3))
    delta[0, 1, 2] = .12
    delta[0, 4, 2] = .03
    np.savez(file, names=["a", "b"], pose=[1], swing=[1], delta=delta)
    with pytest.raises(ValueError, match="Pose bank"):
        module.AscentPairs(file, bank[::-1], 4, "cpu", 1, 0)
    pairs = module.AscentPairs(file, bank, 4, "cpu", 1, .01)
    assert pairs.reset(torch.tensor([3]), torch.tensor([0])).item() == 1
    pairs.probability = 0
    assert pairs.reset(torch.tensor([0]), torch.tensor([0])).item() == 0
    points = torch.ones(2, 5, 3)
    targets = points + 2
    weights = torch.arange(10).view(2, 5)
    swing = torch.tensor([0, 2])
    pairs.apply(torch.tensor([0, 3]), points, targets, weights, swing,
                lambda n, r, device: torch.tensor([[r, 0, 0]]))
    assert swing.tolist() == [0, 1]
    assert weights[1].tolist() == [5, 7, 6, 8, 9]
    assert torch.all(targets[0] == 3)
    expected = points[1] + pairs.delta[0]
    expected[1, 0] += .01
    torch.testing.assert_close(targets[1], expected)
