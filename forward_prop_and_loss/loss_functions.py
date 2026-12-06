"""Compare common loss functions for regression and classification."""
import torch
import torch.nn as nn

# A loss measures error for examples; the loss function averages it for a batch.
targets = torch.tensor([3.0, 5.0, 7.0])
predictions = torch.tensor([2.5, 5.5, 8.0])
print("MSE:", nn.MSELoss()(predictions, targets).item())
print("MAE:", nn.L1Loss()(predictions, targets).item())

# Cross-entropy compares class scores with the correct class index.
class_scores = torch.tensor([[2.0, 0.5, 0.1]])
class_label = torch.tensor([0])
print("CrossEntropy:", nn.CrossEntropyLoss()(class_scores, class_label).item())

# Binary cross-entropy compares a probability with a 0-or-1 target.
probability = torch.tensor([0.9])
binary_target = torch.tensor([1.0])
print("BCE:", nn.BCELoss()(probability, binary_target).item())