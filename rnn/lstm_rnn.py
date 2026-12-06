"""Use an LSTM recurrent network to make one prediction per sequence."""
import torch
import torch.nn as nn


class SimpleRNN(nn.Module):
    def __init__(self):
        super().__init__()
        # An LSTM carries useful information forward as it reads each time step.
        self.rnn = nn.LSTM(input_size=4, hidden_size=16, batch_first=True)
        self.output = nn.Linear(16, 1)

    def forward(self, inputs):
        values, _ = self.rnn(inputs)
        return self.output(values[:, -1, :])


model = SimpleRNN()
fake_sequences = torch.randn(3, 10, 4)
print("Output shape:", model(fake_sequences).shape)