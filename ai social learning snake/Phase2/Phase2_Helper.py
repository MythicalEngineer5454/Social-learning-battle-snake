import numpy as np
import torch
from torch import nn
import os
from collections import namedtuple
import random # Useful for random seeds or future sampling



ACTION_TO_INDEX = {
    "up": 0,
    "down": 1,
    "left": 2,
    "right": 3
}

# Data structure for one (State, Expert Action) pair
Transition = namedtuple('Transition', ('state', 'action'))


class BattlesnakeBC(nn.Module):
    def __init__(self, input_channels=7, board_size=11, output_actions=4):
        super(BattlesnakeBC, self).__init__()
        
        # Convolutional layers, chose cause faster training speed
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Determine the size after convolutions to set up the linear layer
        final_size = 128 * board_size * board_size
        #Linear layer maps the final feature vector to 4 action logits
        self.head = nn.Linear(final_size, output_actions)

    def forward(self, x):
        # x shape: (Batch, C, H, W) 
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        
        # Flatten the feature maps into a vector for the linear layer
        x = x.view(x.size(0), -1) 
        
        # Output 4 logits (one for each action: Up, Down, Left, Right)
        return self.head(x)


