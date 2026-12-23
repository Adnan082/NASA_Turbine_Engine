"""
Train the in-flight sensor estimator on a GPU: three sizes, then the best size with three seeds.

Learns from units 2, 5, 16 and 18, over their whole lives, so that wear counts as normal and only
a sensor that disagrees with the others stands out. Scored on units 10 and 20.
Needs flight_model.py and flight_data.npz. Writes flight_results.zip.
Usage: python train_flight_gpu.py [--smoke] [--data path/to/flight_data.npz]
"""
import json
import sys
import time
import zipfile

import numpy as np
import torch
from safetensors.torch import save_file

from flight_model import SensorEstimator

SMOKE = "--smoke" in sys.argv
SENSORS, CONDITIONS, BATCH = 14, 4, 1024 if SMOKE else 16384
STEPS = 100 if SMOKE else 30_000
SIZES = [{"width": 256, "layers": 3}, {"width": 512, "layers": 4}, {"width": 1024, "layers": 4}]
VAL_ROWS = 2048 if SMOKE else None
SEEDS = [0] if SMOKE else [0, 1, 2]
LR, MAX_HIDDEN = 1e-3, 3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fast = device.type == "cuda" and torch.cuda.is_bf16_supported()
if fast:
    torch.backends.cuda.matmul.allow_tf32 = True

DATA = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else "flight_data.npz"
raw = np.load(DATA)
fit, val = raw["fit_readings"], raw["validation_readings"][::10][:VAL_ROWS]
mean, std = fit.mean(axis=0, dtype=np.float64), fit.std(axis=0, dtype=np.float64)
fit, val = (torch.from_numpy(((x - mean) / std).astype("float32")).to(device) for x in (fit, val))


def hide(n):
    """Hide one to three random sensors in each row."""
    order = torch.rand(n, SENSORS, device=device).argsort(dim=1).argsort(dim=1)
    return (order >= torch.randint(1, MAX_HIDDEN + 1, (n, 1), device=device)).float()


@torch.no_grad()
def validate(net):
    """Error for each sensor when only that sensor is hidden, in standard deviations."""
    net.eval()
    out = []
    for sensor in range(SENSORS):
        total = 0.0
        for x in val.split(65536):
            known = torch.ones(len(x), SENSORS, device=device)
            known[:, sensor] = 0
            guess = net(x[:, :CONDITIONS], x[:, CONDITIONS:], known)[:, sensor].float()
            total += float(((guess - x[:, CONDITIONS + sensor]) ** 2).sum())
        out.append((total / len(val)) ** 0.5)
    net.train()
    return out


def train(size, seed):
    torch.manual_seed(seed)
    net = SensorEstimator(**size).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, LR, total_steps=STEPS, pct_start=0.05)
    history, started = [], time.time()
    for step in range(STEPS):
        x = fit[torch.randint(len(fit), (BATCH,), device=device)]
        sensors, known = x[:, CONDITIONS:], hide(BATCH)
        with torch.autocast(device.type, torch.bfloat16, enabled=fast):
            guess = net(x[:, :CONDITIONS], sensors, known)
        # smooth L1 with a small beta keeps rewarding accuracy once errors are tiny
        loss = torch.nn.functional.smooth_l1_loss(guess.float(), sensors, beta=0.01, reduction="none")
        loss = (loss * (1 - known)).sum() / (1 - known).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if (step + 1) % (STEPS // 5) == 0:
            errors = validate(net)
            history.append(float(np.mean(errors)))
            print(f"  step {step + 1}/{STEPS}: mean error {history[-1]:.5f} sd "
                  f"({(time.time() - started) / 60:.1f} min)", flush=True)
    # the last step is kept, not the best, so validation chooses only the size
    return net, errors, history


if __name__ == "__main__":
    print("Device:", torch.cuda.get_device_name() if device.type == "cuda" else "cpu", flush=True)
    started, trials = time.time(), []
    for size in SIZES:
        print(size, flush=True)
        _, errors, history = train(size, seed=100)
        trials.append({**size, "mean_error": history[-1], "errors": errors, "history": history})
    chosen = {k: min(trials, key=lambda t: t["mean_error"])[k] for k in ("width", "layers")}
    print("Chosen:", chosen, flush=True)
    files = []
    for seed in SEEDS:
        print("Seed", seed, flush=True)
        net, errors, history = train(chosen, seed)
        name = f"flight_estimator_seed{seed}"
        save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, f"{name}.safetensors")
        with open(f"{name}.json", "w") as f:
            json.dump({"name": name, "seed": seed, "params": chosen, "mean": mean.tolist(), "std": std.tolist(),
                       "steps": STEPS, "batch": BATCH, "errors": errors, "history": history,
                       "smoke_test": SMOKE}, f, indent=1)
        files += [f"{name}.safetensors", f"{name}.json"]
        print(f"Saved {name}", flush=True)
    with open("flight_trials.json", "w") as f:
        json.dump({"trials": trials, "device": str(device), "torch": torch.__version__,
                   "minutes": round((time.time() - started) / 60, 1)}, f, indent=1)
    with zipfile.ZipFile("flight_results.zip", "w") as z:
        for name in files + ["flight_trials.json"]:
            z.write(name)
    print("Flight training finished")
