"""Runs the ablation grid and writes results/ablations.csv + results/ablations.png."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nn_scratch.train import run
from nn_scratch.data import load_dataset

DATASET, EPOCHS = "mnist", 10
data = load_dataset(DATASET)
configs = [
    ("sgd lr=0.1",        dict(optimizer="sgd", lr=0.1)),
    ("momentum lr=0.05",  dict(optimizer="momentum", lr=0.05)),
    ("adam lr=1e-3",      dict(optimizer="adam", lr=1e-3)),
    ("adam lr=1e-2",      dict(optimizer="adam", lr=1e-2)),
    ("adam + dropout .3", dict(optimizer="adam", lr=1e-3, dropout=0.3)),
    ("adam + l2 1e-4",    dict(optimizer="adam", lr=1e-3, l2=1e-4)),
]
rows, curves = [], {}
for name, cfg in configs:
    print("==", name)
    _, hist = run(DATASET, epochs=EPOCHS, data=data, verbose=False, **cfg)
    curves[name] = [h["test_acc"] for h in hist]
    rows.append([name, hist[-1]["train_loss"], hist[-1]["test_acc"]])
with open("results/ablations.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["config", "final_train_loss", "final_test_acc"]); w.writerows(rows)
for name, c in curves.items():
    plt.plot(range(1, EPOCHS + 1), c, label=name)
plt.xlabel("epoch"); plt.ylabel("test accuracy"); plt.legend(); plt.grid(alpha=.3)
plt.savefig("results/ablations.png", dpi=150, bbox_inches="tight")
