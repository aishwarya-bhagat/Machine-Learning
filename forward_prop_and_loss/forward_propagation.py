"""Pass one input through two neural-network layers by hand."""
import torch

# The input has two features; the hidden layer has three neurons.
inputs = torch.tensor([[1.0, 2.0]])
weights_1 = torch.randn(2, 3)
bias_1 = torch.zeros(3)
weights_2 = torch.randn(3, 1)
bias_2 = torch.zeros(1)

# Each layer multiplies by weights and adds bias; ReLU adds a simple nonlinearity.
hidden = torch.relu(inputs @ weights_1 + bias_1)
prediction = hidden @ weights_2 + bias_2
print("Forward pass output:", prediction.item())