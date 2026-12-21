"""
Search RUL network settings on a GPU, then train the best of each family with three seeds.

Every trial learns from fit engines and is scored on validation_select. This replaces the
settings inherited from v1, which were found on all 709 engines.
Needs models.py and train_data.npz. Adds to colab_results.zip. Usage: python search_rul_gpu.py [--smoke]
"""
import json
import sys
import time
import zipfile

import numpy as np
import torch
from safetensors.torch import save_file

from models import MAX_RUL, NETWORKS

SMOKE = "--smoke" in sys.argv
TRIALS, SEEDS = (1, [0]) if SMOKE else (20, [0, 1, 2])
WINDOW, PATIENCE = 50, 6
MAX_EPOCHS = 2 if SMOKE else 40
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
raw = np.load("train_data.npz")
data = {k: torch.from_numpy(raw[k]).to(device) for k in raw.files}
offsets = torch.arange(1 - WINDOW, 1, device=device)
index = ((data["fit_cycle"] >= WINDOW) | (data["fit_cycle"] % 5 == 1)).nonzero().squeeze(1)
if SMOKE:
    index = index[:1024]


def sample(family, rng):
    training = {"lr": float(10 ** rng.uniform(-3.9, -2.8)), "batch": int(rng.choice([128, 256, 512])),
                "weight_decay": float(10 ** rng.uniform(-5, -2)), "noise": float(rng.choice([0, 0.02, 0.05]))}
    dropout = float(rng.uniform(0.05, 0.4))
    if family == "transformer":
        net = {"width": int(rng.choice([64, 96, 128])), "heads": int(rng.choice([4, 8])),
               "layers": int(rng.choice([2, 3, 4])), "dropout": dropout}
    else:
        net = {"filters": int(rng.choice([32, 64, 128])), "kernel": int(rng.choice([3, 5, 7])),
               "hidden": int(rng.choice([32, 64, 128])), "layers": int(rng.choice([1, 2])), "dropout": dropout}
    return {"net": net, "training": training}


def windows(kind, rows):
    return data[f"{kind}_values"][data[f"{kind}_ends"][rows][:, None] + offsets]


@torch.no_grad()
def validate(net):
    net.eval()
    rows = torch.arange(len(data["val_ends"]), device=device)
    out = torch.cat([net(windows("val", r)) for r in rows.split(2048)]).clamp(0, MAX_RUL)
    return float(((out - data["val_rul"]) ** 2).mean().sqrt())


def train(family, setting, seed):
    torch.manual_seed(seed)
    t = setting["training"]
    net = NETWORKS[family](**setting["net"]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
    history, best, state = [], float("inf"), None
    for epoch in range(MAX_EPOCHS):
        net.train()
        for rows in index[torch.randperm(len(index), device=device)].split(t["batch"]):
            x = windows("fit", rows)
            loss = ((net(x + torch.randn_like(x) * t["noise"]) - data["fit_rul"][rows]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 100.0)
            optimizer.step()
        history.append(validate(net))
        scheduler.step(history[-1])
        if history[-1] < best:
            best, state = history[-1], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if len(history) - 1 - int(np.argmin(history)) >= PATIENCE:
            break
    return best, state, history


if __name__ == "__main__":
    print("Device:", device, flush=True)
    started, trials, files = time.time(), [], []
    for family in NETWORKS:
        rng = np.random.RandomState(20261221)
        for n in range(TRIALS):
            setting = sample(family, rng)
            best, _, history = train(family, setting, seed=100)
            trials.append({"family": family, **setting, "val_rmse": best, "epochs": len(history)})
            print(f"{family} trial {n + 1}/{TRIALS}: {best:.3f} ({(time.time() - started) / 60:.1f} min)", flush=True)
        chosen = min((x for x in trials if x["family"] == family), key=lambda x: x["val_rmse"])
        for seed in SEEDS:
            best, state, history = train(family, chosen, seed)
            name = f"search_{family}_seed{seed}"
            save_file(state, f"{name}.safetensors")
            with open(f"{name}.json", "w") as f:
                json.dump({"name": name, "family": family, "seed": seed, "params": chosen["net"],
                           "training": chosen["training"], "val_rmse": best, "history": history,
                           "smoke_test": SMOKE}, f, indent=1)
            files += [f"{name}.safetensors", f"{name}.json"]
            print(f"{name}: {best:.3f}", flush=True)
    with open("search_trials.json", "w") as f:
        json.dump({"trials": trials, "device": str(device), "torch": torch.__version__,
                   "minutes": round((time.time() - started) / 60, 1)}, f, indent=1)
    with zipfile.ZipFile("colab_results.zip", "a") as z:
        for name in files + ["search_trials.json"]:
            z.write(name)
    print("RUL search finished")
