import numpy as np


def load_dataset(name="mnist", seed=0):
    """Returns Xtr, ytr, Xte, yte with X scaled to [0, 1]."""
    if name == "digits":  # tiny 8x8 set bundled with scikit-learn, for quick tests
        from sklearn.datasets import load_digits
        X, y = load_digits(return_X_y=True)
        X = X / 16.0
        idx = np.random.default_rng(seed).permutation(len(X))
        X, y = X[idx], y[idx]
        cut = int(0.8 * len(X))
        return X[:cut], y[:cut], X[cut:], y[cut:]
    from sklearn.datasets import fetch_openml
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    X = X.astype(np.float64) / 255.0
    y = y.astype(np.int64)
    return X[:60000], y[:60000], X[60000:], y[60000:]
