"""
Train the healthy-baseline sensor model on N-CMAPSS development engines (docs/paper_protocol.md, Step C).

Learns from healthy flights only (health state 1), chosen by the label, never using it as an input.
Each model estimates every sensor from the flight conditions and the other sensors, with 1 to 3 sensors
hidden at random, so any suspect sensor can be left out. Noise is added afresh to every batch at the
model's noise level (a fixed sigma per sensor, from the pack).

Phases, each its own run (every model is saved as soon as it is trained; a rerun skips finished ones):
  size   choose the size: leave one development file out, at 1x noise, three sizes (15 models)
  cv     cross-fitting: the chosen size, 5 engine folds x 5 noise levels (25 models)
  final  the chosen size on all 33 engines, one per noise level (5 models)

Usage: python train_ncmapss_gpu.py --phase size|cv|final [--data folder] [--out folder] [--smoke]
Needs flight_model.py, ncmapss_data.npz and ncmapss_meta.json in --data (default: this folder).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from flight_model import SensorEstimator


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


PHASE = arg("--phase", "size")
DATA, OUT = Path(arg("--data", ".")), Path(arg("--out", "ncmapss_results"))
SMOKE = "--smoke" in sys.argv
SENSORS, CONDITIONS = 14, 4
BATCH, STEPS = (1024, 100) if SMOKE else (16384, 30_000)
SIZES = [{"width": 128, "layers": 3}, {"width": 256, "layers": 3}, {"width": 512, "layers": 4}]
LR, MAX_HIDDEN, SEED = 1e-3, 3, 0
VALIDATION_ROWS = 2_000 if SMOKE else 200_000
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fast = device.type == "cuda" and torch.cuda.is_bf16_supported()
if fast:
    torch.backends.cuda.matmul.allow_tf32 = True

meta = json.loads((DATA / "ncmapss_meta.json").read_text())
raw = np.load(DATA / "ncmapss_data.npz")
readings, healthy = raw["readings"], raw["healthy"]
groups = {"file": raw["file_index"], "fold": raw["fold"]}
LEVELS = meta["noise_levels"]


def hide(n):
    """Hide one to three random sensors in each row (1 = the network may use it)."""
    order = torch.rand(n, SENSORS, device=device).argsort(dim=1).argsort(dim=1)
    return (order >= torch.randint(1, MAX_HIDDEN + 1, (n, 1), device=device)).float()


def prepare(train_rows, level):
    """Standardise with the training rows' own mean and SD; noise sigma in standard units."""
    x = readings[train_rows]
    mean, std = x.mean(axis=0, dtype=np.float64), x.std(axis=0, dtype=np.float64)
    sigma = np.asarray(meta["noise_sigma"][level]) / std[CONDITIONS:]
    to_gpu = lambda a: torch.from_numpy(((a - mean) / std).astype("float32")).to(device)
    return to_gpu, mean, std, torch.tensor(sigma, dtype=torch.float32, device=device)


@torch.no_grad()
def validate(net, x, sigma):
    """Error of each sensor when only it is hidden, on noisy held-out healthy rows (fixed noise seed)."""
    net.eval()
    g = torch.Generator(device=device).manual_seed(1)
    noisy = x.clone()
    noisy[:, CONDITIONS:] += torch.randn(noisy[:, CONDITIONS:].shape, generator=g, device=device) * sigma
    out = []
    for sensor in range(SENSORS):
        total = 0.0
        for part in noisy.split(65536):
            known = torch.ones(len(part), SENSORS, device=device)
            known[:, sensor] = 0
            guess = net(part[:, :CONDITIONS], part[:, CONDITIONS:], known)[:, sensor].float()
            total += float(((guess - part[:, CONDITIONS + sensor]) ** 2).sum())
        out.append((total / len(noisy)) ** 0.5)
    net.train()
    return out


def train(name, size, train_rows, val_rows, level):
    if (OUT / f"{name}.json").exists():
        print(f"{name}: already trained, skipped", flush=True)
        return json.loads((OUT / f"{name}.json").read_text())
    to_gpu, mean, std, sigma = prepare(train_rows, level)
    fit = to_gpu(readings[train_rows])
    pick = np.random.default_rng(1).permutation(val_rows)[:VALIDATION_ROWS] if len(val_rows) else val_rows
    val = to_gpu(readings[np.sort(pick)]) if len(pick) else None
    torch.manual_seed(SEED)
    net = SensorEstimator(**size).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, LR, total_steps=STEPS, pct_start=0.05)
    started = time.time()
    for step in range(STEPS):
        x = fit[torch.randint(len(fit), (BATCH,), device=device)]
        sensors = x[:, CONDITIONS:] + torch.randn(BATCH, SENSORS, device=device) * sigma
        known = hide(BATCH)
        with torch.autocast(device.type, torch.bfloat16, enabled=fast):
            guess = net(x[:, :CONDITIONS], sensors, known)
        loss = torch.nn.functional.smooth_l1_loss(guess.float(), sensors, beta=0.01, reduction="none")
        loss = (loss * (1 - known)).sum() / (1 - known).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    errors = validate(net, val, sigma) if val is not None else None
    record = {"name": name, "phase": PHASE, "params": size, "noise_level": level, "seed": SEED, "steps": STEPS,
              "batch": BATCH, "train_rows": int(len(train_rows)), "validation_rows": int(len(pick)),
              "mean": mean.tolist(), "std": std.tolist(), "errors_sd": errors,
              "mean_error_sd": float(np.mean(errors)) if errors else None,
              "minutes": round((time.time() - started) / 60, 2), "smoke_test": SMOKE}
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(OUT / f"{name}.safetensors"))
    (OUT / f"{name}.json").write_text(json.dumps(record, indent=1))
    shown = f"{record['mean_error_sd']:.4f}" if errors else "-"
    print(f"Saved {name}: held-out error {shown} sd ({record['minutes']} min)", flush=True)
    return record


def chosen_size():
    trials = [json.loads(p.read_text()) for p in OUT.glob("size_*.json")]
    if len(trials) < len(SIZES) * len(meta["files"]) and not SMOKE:
        raise SystemExit("run --phase size first (all 15 models)")
    score = {json.dumps(s): np.mean([t["mean_error_sd"] for t in trials if t["params"] == s]) for s in SIZES
             if any(t["params"] == s for t in trials)}
    best = json.loads(min(score, key=score.get))
    (OUT / "chosen_size.json").write_text(json.dumps({"chosen": best, "mean_error_sd_by_size": score}, indent=1))
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Device:", torch.cuda.get_device_name() if device.type == "cuda" else "cpu", "| phase", PHASE, flush=True)
    is_healthy = np.flatnonzero(healthy)
    if PHASE == "size":
        files = range(1 if SMOKE else len(meta["files"]))
        for size in SIZES[:1] if SMOKE else SIZES:
            for f in files:
                held = groups["file"][is_healthy] == f
                train(f"size_w{size['width']}_l{size['layers']}_without_file{f}", size,
                      is_healthy[~held], is_healthy[held], "1.0")
        print("Chosen:", chosen_size(), flush=True)
    elif PHASE == "cv":
        size = chosen_size()
        for level in LEVELS[:2] if SMOKE else LEVELS:
            for k in range(1 if SMOKE else 5):
                held = groups["fold"][is_healthy] == k
                train(f"cv_noise{level}_fold{k}", size, is_healthy[~held], is_healthy[held], level)
    elif PHASE == "final":
        size = chosen_size()
        for level in LEVELS[:2] if SMOKE else LEVELS:
            train(f"final_noise{level}", size, is_healthy, np.array([], dtype=np.int64), level)
    else:
        raise SystemExit(f"unknown phase: {PHASE}")
    print(f"Phase {PHASE} finished", flush=True)


if __name__ == "__main__":
    main()
