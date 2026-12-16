"""Multi-layer perceptron implemented with NumPy only (no DL framework)."""
import numpy as np


class Dense:
    def __init__(self, n_in, n_out, l2=0.0, rng=None):
        rng = rng or np.random.default_rng(0)
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out))  # He init
        self.b = np.zeros(n_out)
        self.l2 = l2
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x, train=True):
        self.x = x
        return x @ self.W + self.b

    def backward(self, g):
        self.dW = self.x.T @ g + self.l2 * self.W
        self.db = g.sum(axis=0)
        return g @ self.W.T

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def forward(self, x, train=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, g):
        return g * self.mask

    def params(self):
        return []


class Dropout:
    """Inverted dropout: scale at train time so inference needs no change."""

    def __init__(self, p, rng):
        self.p, self.rng = p, rng

    def forward(self, x, train=True):
        if not train or self.p == 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.p) / (1.0 - self.p)
        return x * self.mask

    def backward(self, g):
        return g if self.mask is None else g * self.mask

    def params(self):
        return []


def softmax_cross_entropy(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)  # numerical stability
    exp = np.exp(z)
    p = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    grad = p.copy()
    grad[np.arange(n), y] -= 1.0
    return loss, grad / n


class MLP:
    def __init__(self, sizes, dropout=0.0, l2=0.0, seed=0):
        rng = np.random.default_rng(seed)
        self.l2 = l2
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Dense(sizes[i], sizes[i + 1], l2, rng))
            if i < len(sizes) - 2:
                self.layers.append(ReLU())
                if dropout > 0:
                    self.layers.append(Dropout(dropout, rng))

    def forward(self, x, train=True):
        for layer in self.layers:
            x = layer.forward(x, train)
        return x

    def loss_and_grad(self, x, y):
        logits = self.forward(x, train=True)
        ce, g = softmax_cross_entropy(logits, y)
        for layer in reversed(self.layers):
            g = layer.backward(g)
        reg = 0.5 * self.l2 * sum((l.W ** 2).sum() for l in self.layers if isinstance(l, Dense))
        return ce + reg

    def params(self):
        return [pg for layer in self.layers for pg in layer.params()]

    def predict(self, x):
        return self.forward(x, train=False).argmax(axis=1)
