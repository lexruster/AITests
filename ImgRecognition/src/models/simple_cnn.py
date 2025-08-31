from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Small CNN for multi-label classification of 1-channel images.

    Outputs raw logits of shape (batch, num_classes).
    """

    def __init__(self, num_classes: int = 4, channels: Optional[List[int]] = None) -> None:
        super().__init__()
        if channels is None:
            channels = [16, 32, 64, 128]

        layers: List[nn.Module] = []
        in_channels = 1
        for out_channels in channels:
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x  # logits


