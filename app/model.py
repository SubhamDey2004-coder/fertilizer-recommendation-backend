import torch
import torch.nn as nn


class FertilizerNet(nn.Module):

    def __init__(self, input_dim, num_classes):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, 16),

            nn.ReLU(),

            nn.Dropout(0.35),

            nn.Linear(16, num_classes)
        )

    def forward(self, x):

        return self.network(x)