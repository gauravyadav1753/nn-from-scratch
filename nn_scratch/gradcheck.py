"""Numerical gradient checking (centered differences)."""
import numpy as np
from .model import MLP


def gradient_check(model, x, y, eps=1e-5, n_samples=10, seed=0):
    rng = np.random.default_rng(seed)
    model.loss_and_grad(x, y)
    analytic = [(p, g.copy()) for p, g in model.params()]
    worst = 0.0
    for p, g in analytic:
        flat_p, flat_g = p.reshape(-1), g.reshape(-1)  # views into the real arrays
        for idx in rng.choice(flat_p.size, size=min(n_samples, flat_p.size), replace=False):
            old = flat_p[idx]
            flat_p[idx] = old + eps
            lp = model.loss_and_grad(x, y)
            flat_p[idx] = old - eps
            lm = model.loss_and_grad(x, y)
            flat_p[idx] = old
            num = (lp - lm) / (2 * eps)
            rel = abs(num - flat_g[idx]) / max(1e-8, abs(num) + abs(flat_g[idx]))
            worst = max(worst, rel)
    return worst


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    x = rng.normal(size=(8, 6))
    y = rng.integers(0, 3, size=8)
    m = MLP([6, 5, 3], l2=1e-2)
    print("max relative error:", gradient_check(m, x, y))
