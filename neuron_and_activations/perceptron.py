"""Calculate the output of one simple artificial neuron."""
import torch

# A neuron multiplies inputs by weights, adds a bias, then applies an activation.
inputs = torch.tensor([1.0, 2.0])
weights = torch.tensor([0.5, -0.3])
bias = torch.tensor(0.1)
weighted_sum = torch.dot(weights, inputs) + bias

# The step rule fires 1 when the weighted sum is positive, otherwise 0.
print("Perceptron output:", int(weighted_sum > 0))