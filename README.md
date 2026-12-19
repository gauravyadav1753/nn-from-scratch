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

## Results (MNIST test accuracy after 10 epochs)

| Configuration | Test accuracy |
|---|---:|
| SGD, lr=0.1 | 97.66% |
| Momentum, lr=0.05 | 97.94% |
| Adam, lr=1e-3 | 97.78% |
| Adam, lr=1e-2 | 97.43% |
| Adam + dropout 0.3 | 98.03% |
| Adam + L2 1e-4 | 97.80% |

![MNIST ablation test accuracy by epoch](results/ablations.png)

Gradient check max relative error: 2.27e-8

## Findings

In this 10-epoch MNIST experiment, the six configurations reached between 97.43% and 98.03% test accuracy. Adam with dropout achieved the highest final accuracy at 98.03%, narrowly above Momentum at 97.94%. Increasing Adam's learning rate from 1e-3 to 1e-2 lowered its final accuracy from 97.78% to 97.43%, so the higher rate was less effective in this run. L2 regularization reached 97.80%, nearly the same as plain Adam; these are single-run results, so the small differences do not establish that one configuration is generally better. The numerical gradient check's maximum relative error was 2.27e-8, indicating close agreement for the parameters checked.
