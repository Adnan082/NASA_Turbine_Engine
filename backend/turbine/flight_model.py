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


def load_detector(folder):
    """The detector saved by training/evaluate_flight.py, with its estimator networks."""
    import json
    from pathlib import Path

    import numpy as np
    from safetensors.torch import load_file

    from .freeze import file_sha256
    from .sensor_faults import Detector

    folder = Path(folder)
    spec = json.loads((folder / "detector.json").read_text(encoding="utf-8"))
    nets = []
    for name, expected in spec["files"].items():
        if file_sha256(folder / name) != expected:
            raise RuntimeError(f"{name} is missing or changed")
        net = SensorEstimator(**spec["params"])
        net.load_state_dict(load_file(folder / name))
        nets.append(net.eval())

    @torch.no_grad()
    def estimate(conditions, sensors, known):
        c, s, k = (torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in (conditions, sensors, known))
        return torch.stack([net(c, s, k) for net in nets]).mean(dim=0).numpy()

    return Detector(estimate, spec["mean"], spec["std"], spec["sigma"], spec["thresholds"]), spec
