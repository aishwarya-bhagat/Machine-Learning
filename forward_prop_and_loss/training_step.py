"""Run one complete training step: predict, measure error, and update."""
import torch
import torch.nn as nn

inputs = torch.tensor([[1.0, 2.0]])
target = torch.tensor([[1.0]])
model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# The optimizer uses gradients to adjust weights in a direction that lowers loss.
loss = nn.MSELoss()(model(inputs), target)
optimizer.zero_grad()
loss.backward()
optimizer.step()
print("Loss before the update:", loss.item())