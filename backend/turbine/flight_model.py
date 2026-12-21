"""Estimates each in-flight sensor from the flight conditions and the other sensors."""
import torch
from torch import nn


class SensorEstimator(nn.Module):
    """
    Works on one second at a time, in standardised units. `known` is 1 for sensors the network may
    use and 0 for sensors hidden from it, so any suspect sensor can be left out of every estimate.
    """

    def __init__(self, conditions=4, sensors=14, width=512, layers=4):
        super().__init__()
        self.first = nn.Linear(conditions + 2 * sensors, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                                  nn.Linear(width, width)) for _ in range(layers))
        self.last = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, sensors))

    def forward(self, conditions, sensors, known):
        x = self.first(torch.cat([conditions, sensors * known, known], dim=1))
        for block in self.blocks:
            x = x + block(x)
        return self.last(x)
