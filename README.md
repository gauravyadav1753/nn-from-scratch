# Neural Network & Optimizers from Scratch (NumPy)

A multi-layer perceptron with manual backpropagation, written with NumPy only. Includes SGD, Momentum and Adam
optimizers, dropout, L2 regularization, numerical gradient checking, and a check against PyTorch.

## What is implemented
- Dense / ReLU / inverted Dropout layers, He initialization, numerically stable softmax cross-entropy
- Vectorized forward and backward passes (`nn_scratch/model.py`)
- SGD, Momentum, Adam written from the update equations (`nn_scratch/optim.py`)
- Gradient checking with centered differences (`nn_scratch/gradcheck.py`)
- `compare_pytorch.py`: same weights, same data -> loss and gradients compared with `torch`

## Run
```bash
pip install -r requirements.txt
pytest                                   # gradient check + learning test
python -m nn_scratch.gradcheck           # prints max relative error
python -m nn_scratch.train --dataset mnist --optimizer adam --epochs 10
python ablate.py                         # writes results/ablations.csv and .png
python compare_pytorch.py
```

## Results (fill with your own numbers after running)
| Config | Test accuracy |
|---|---|
| SGD lr=0.1 | XX |
| Momentum lr=0.05 | XX |
| Adam lr=1e-3 | XX |
| Adam + dropout 0.3 | XX |
| Adam + L2 1e-4 | XX |

Gradient check max relative error: XX (tested value on a small random net: ~2e-8)

## Findings
Write 4-5 honest sentences here: which optimizer converged fastest, effect of dropout/L2, what surprised you.
