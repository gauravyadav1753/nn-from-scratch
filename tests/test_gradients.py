import numpy as np
from nn_scratch import MLP
from nn_scratch.gradcheck import gradient_check


def test_gradients_match_numerical():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(8, 6)), rng.integers(0, 3, size=8)
    assert gradient_check(MLP([6, 5, 3], l2=1e-2), x, y) < 1e-6


def test_learns_digits():
    from nn_scratch.train import run
    _, hist = run("digits", epochs=15, hidden=(64,), verbose=False)
    assert hist[-1]["test_acc"] > 0.93
