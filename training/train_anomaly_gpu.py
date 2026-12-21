"""
Train the anomaly models on a GPU: v1's recipe, for the comparison, and the distance detector.

The v1 recipe matches training/train_anomaly.py: every full window, 100 epochs, constant
learning rate. Needs models.py and train_data.npz. Adds to colab_results.zip.
Usage: python train_anomaly_gpu.py [--smoke]
"""
import json
import sys
import zipfile

import numpy as np
import torch
from safetensors.torch import save_file

from models import ANOMALY_LR, ANOMALY_PARAMS, Autoencoder, DistanceDetector

SMOKE = "--smoke" in sys.argv
EPOCHS, BATCH, WINDOW, SEED = (1 if SMOKE else 100), 256, 50, 0
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
raw = np.load("train_data.npz")
values, ends = (torch.from_numpy(raw[k]).to(device) for k in ("fit_values", "fit_ends"))
offsets = torch.arange(1 - WINDOW, 1, device=device)


def windows(rows):
    return values[ends[rows][:, None] + offsets]


torch.manual_seed(SEED)
index = torch.from_numpy(np.flatnonzero(raw["fit_cycle"] >= WINDOW)).to(device)
if SMOKE:
    index = index[:1024]
net = Autoencoder(**ANOMALY_PARAMS).to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=ANOMALY_LR)
history = []
for epoch in range(EPOCHS):
    batches, total = index[torch.randperm(len(index), device=device)].split(BATCH), 0.0
    for rows in batches:
        x = windows(rows)
        loss = ((net(x) - x) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.detach()
    history.append(float(total) / len(batches))
    if epoch % 10 == 9:
        print(f"v1 recipe epoch {epoch + 1}: {history[-1]:.6f}", flush=True)
save_file({k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, "anomaly_v1.safetensors")
with open("anomaly_v1.json", "w") as f:
    json.dump({"recipe": "v1", "seed": SEED, "windows": len(index), "epochs": EPOCHS, "device": str(device),
               "smoke_test": SMOKE, "history": history}, f, indent=1)

early = np.flatnonzero(raw["fit_early"])
averages = np.concatenate([windows(torch.from_numpy(r).to(device)).double().mean(dim=1).cpu().numpy()
                           for r in np.array_split(early, 20)])
detector = DistanceDetector.fit(averages, raw["fit_fleet"][early])
save_file({"mean": torch.from_numpy(detector.mean), "precision": torch.from_numpy(detector.precision)},
          "anomaly_distance.safetensors")
with zipfile.ZipFile("colab_results.zip", "a") as z:
    for name in ("anomaly_v1.safetensors", "anomaly_v1.json", "anomaly_distance.safetensors"):
        z.write(name)
print("Anomaly models finished")
