"""Compare common activation functions used in neural networks."""
import torch
import torch.nn.functional as functional

values = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])

# Activations shape a neuron's score; softmax turns scores into probabilities.
outputs = {
    "step": (values > 0).float(),
    "sigmoid": torch.sigmoid(values),
    "tanh": torch.tanh(values),
    "relu": torch.relu(values),
    "gelu": functional.gelu(values),
    "softmax": torch.softmax(values, dim=0),
}

for name, output in outputs.items():
    print(f"{name:8s}", output.numpy().round(3))