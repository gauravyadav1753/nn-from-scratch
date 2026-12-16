import argparse, json, time
import numpy as np
from .model import MLP
from .optim import OPTIMIZERS
from .data import load_dataset


def accuracy(model, X, y, bs=2000):
    pred = np.concatenate([model.predict(X[i:i + bs]) for i in range(0, len(X), bs)])
    return float((pred == y).mean())


def run(dataset="mnist", optimizer="adam", lr=1e-3, hidden=(256, 128), epochs=10,
        batch_size=128, dropout=0.0, l2=0.0, seed=0, data=None, verbose=True):
    Xtr, ytr, Xte, yte = data or load_dataset(dataset, seed)
    model = MLP([Xtr.shape[1], *hidden, 10], dropout=dropout, l2=l2, seed=seed)
    opt = OPTIMIZERS[optimizer](lr=lr)
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(epochs):
        order = rng.permutation(len(Xtr))
        losses = []
        for i in range(0, len(Xtr), batch_size):
            b = order[i:i + batch_size]
            losses.append(model.loss_and_grad(Xtr[b], ytr[b]))
            opt.step(model.params())
        rec = dict(epoch=ep + 1, train_loss=float(np.mean(losses)),
                   test_acc=accuracy(model, Xte, yte))
        hist.append(rec)
        if verbose:
            print(rec)
    return model, hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "digits"])
    ap.add_argument("--optimizer", default="adam", choices=list(OPTIMIZERS))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--l2", type=float, default=0.0)
    a = ap.parse_args()
    t = time.time()
    _, hist = run(a.dataset, a.optimizer, a.lr, epochs=a.epochs, dropout=a.dropout, l2=a.l2)
    print(f"final test accuracy: {hist[-1]['test_acc']:.4f}  ({time.time() - t:.0f}s)")
    json.dump(hist, open(f"results/{a.dataset}_{a.optimizer}.json", "w"), indent=2)
