# Self-Pruning Neural Network

## Overview

This project implements a neural network that learns to prune its own weights during training using learnable gates.

## Approach

* Each weight is multiplied by a sigmoid gate
* Gates are learned during training
* L1 regularization is applied to encourage sparsity

## Loss Function

Total Loss = CrossEntropyLoss + λ × SparsityLoss

## Results

| Lambda | Accuracy | Sparsity |
| ------ | -------- | -------- |
| 0.5    | 18.47%    | 11.99%    |

## Observations

* The model successfully learns to reduce some weights
* Increasing λ increases pruning but reduces accuracy
* Limited epochs and dataset size restrict full sparsity

## Notes

Due to time and compute constraints, training was performed on a subset of CIFAR-10 with fewer epochs. Increasing training time improves sparsity.

## How to Run

```bash
pip install torch torchvision
python pruning_layer.py
```
