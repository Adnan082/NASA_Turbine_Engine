"""
The same five training runs as training/train_rul.py, on a GPU (made for Google Colab).

Needs only this file, models.py and train_data.npz, all packed by training/pack_for_colab.py.
Writes rul_runs.zip. Usage: python train_rul_gpu.py [--smoke]
"""
import json
import sys
import time
import zipfile

import numpy as np
import torch
from safetensors.torch import save_file

from models import MAX_RUL, RUL_LR, RUL_PARAMS, RULNet

RUNS = [("v3", 0, 1.0), ("v3", 1, 1.0), ("v3", 2, 1.0), ("v3", 0, 0.5), ("v1", 0, 1.0)]
BATCH, WINDOW, STOP_PATIENCE = 256, 50, 6
MAX_EPOCHS = {"v3": 30, "v1": 100}
SMOKE = "--smoke" in sys.argv
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
raw = np.load("train_data.npz")
data = {k: torch.from_numpy(raw[k]).to(device) for k in raw.files}
offsets = torch.arange(1 - WINDOW, 1, device=device)


def windows(kind, rows):
    return data[f"{kind}_values"][data[f"{kind}_ends"][rows][:, None] + offsets]


@torch.no_grad()
def validate(net):
    net.eval()
    rows = torch.arange(len(data["val_ends"]), device=device)
    out = torch.cat([net(windows("val", r)) for r in rows.split(2048)]).clamp(0, MAX_RUL)
    error = out - data["val_rul"]
    return float((error ** 2).mean().sqrt()), float(error.abs().mean())


def train(recipe, seed, fraction):
    name = f"rul_{recipe}_seed{seed}" + (f"_frac{fraction}" if fraction < 1 else "")
    torch.manual_seed(seed)
    cycle = data["fit_cycle"]
    chosen = cycle >= WINDOW if recipe == "v1" else (cycle >= WINDOW) | (cycle % 5 == 1)
    if fraction < 1:
        chosen = chosen & data["fit_half"]
    index = chosen.nonzero().squeeze(1)
    if SMOKE:
        index = index[:1024]
    net = RULNet(**RUL_PARAMS).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=RUL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5 if recipe == "v1" else 2, factor=0.5)
    history, best, best_epoch, state = [], float("inf"), 0, None
    for epoch in range(1, (2 if SMOKE else MAX_EPOCHS[recipe]) + 1):
        started, total = time.time(), 0.0
        net.train()
        batches = index[torch.randperm(len(index), device=device)].split(BATCH)
        for rows in batches:
            optimizer.zero_grad()
            loss = ((net(windows("fit", rows)) - data["fit_rul"][rows]) ** 2).mean()
            loss.backward()
            optimizer.step()
            total += loss.detach()
        record = {"train_mse": float(total) / len(batches)}
        if recipe == "v3":
            record["val_rmse"], record["val_mae"] = validate(net)
        score = record.get("val_rmse", record["train_mse"])
        scheduler.step(score)
        if recipe == "v1" or score < best:
            best, best_epoch = score, epoch
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        record["seconds"] = round(time.time() - started, 1)
        history.append(record)
        print(name, "epoch", epoch, record, flush=True)
        if recipe == "v3" and epoch - best_epoch >= STOP_PATIENCE:
            break
    save_file(state, f"{name}.safetensors")
    with open(f"{name}.json", "w") as f:
        json.dump({"name": name, "recipe": recipe, "seed": seed, "fraction": fraction, "windows": len(index),
                   "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                   "torch": torch.__version__, "smoke_test": SMOKE, "history": history}, f, indent=1)
    return name


if __name__ == "__main__":
    print("Device:", device)
    names = [train(*run) for run in RUNS]
    with zipfile.ZipFile("rul_runs.zip", "w") as z:
        for name in names:
            z.write(f"{name}.safetensors")
            z.write(f"{name}.json")
    print("Finished: rul_runs.zip")
