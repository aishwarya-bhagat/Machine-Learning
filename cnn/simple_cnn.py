"""Build a small convolutional neural network for 28x28 grayscale images."""
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Convolution filters learn to spot small patterns such as edges.
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(16 * 7 * 7, 10)

    def forward(self, inputs):
        values = self.pool(torch.relu(self.conv1(inputs)))
        values = self.pool(torch.relu(self.conv2(values)))
        values = values.flatten(1)
        return self.fc(values)


model = SimpleCNN()
fake_images = torch.randn(4, 1, 28, 28)
print("Output shape:", model(fake_images).shape)