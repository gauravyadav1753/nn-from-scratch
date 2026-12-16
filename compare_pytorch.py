"""Checks that the from-scratch MLP matches PyTorch: same loss and same gradients."""
import numpy as np
import torch
from nn_scratch import MLP

rng = np.random.default_rng(0)
x = rng.normal(size=(32, 20))
y = rng.integers(0, 5, size=32)

mine = MLP([20, 16, 5], seed=0)
loss_mine = mine.loss_and_grad(x, y)
dense = [l for l in mine.layers if hasattr(l, "W")]

t_layers = [torch.nn.Linear(20, 16), torch.nn.ReLU(), torch.nn.Linear(16, 5)]
net = torch.nn.Sequential(*t_layers).double()
with torch.no_grad():
    for tl, ml in zip([t_layers[0], t_layers[2]], dense):
        tl.weight.copy_(torch.tensor(ml.W.T)); tl.bias.copy_(torch.tensor(ml.b))
loss_t = torch.nn.functional.cross_entropy(net(torch.tensor(x)), torch.tensor(y))
loss_t.backward()

print("loss  scratch vs torch:", loss_mine, loss_t.item())
for i, (tl, ml) in enumerate(zip([t_layers[0], t_layers[2]], dense)):
    err = np.abs(tl.weight.grad.numpy().T - ml.dW).max()
    print(f"layer {i} max |grad diff|: {err:.2e}")
