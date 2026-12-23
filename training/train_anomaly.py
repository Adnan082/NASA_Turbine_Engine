"""
Train an LSTM autoencoder on fit engines only.

  --recipe v3  windows from the first 30% of each engine's life
  --recipe v1  all full windows, as v1 was trained

Usage: python training/train_anomaly.py --recipe v3
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors.torch import save_file

from common import RUNS, WINDOW, fit_transform, windows_and_target
from fast_step import WORKERS, parallel_reconstruction_step
from turbine.models import ANOMALY_LR, ANOMALY_PARAMS, Autoencoder

EPOCHS, BATCH, SEED, EARLY_LIFE = 100, 256, 0, 0.30


def early_life(rows):
    """Full windows from the first 30% of life. Uses the label, so training only."""
    return ((rows["cycle"] >= WINDOW) & (rows["cycle"] <= EARLY_LIFE * (rows["cycle"] + rows["left"]))).to_numpy()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--recipe", choices=["v3", "v1"], required=True)
    recipe = args.parse_args().recipe
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    fit = windows_and_target(fit_transform(), "fit")
    index = np.flatnonzero(early_life(fit.rows) if recipe == "v3" else fit.rows["cycle"] >= WINDOW)
    rng = np.random.RandomState(SEED)

    net = Autoencoder(**ANOMALY_PARAMS)
    optimizer = torch.optim.Adam(net.parameters(), lr=ANOMALY_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    history, started, pool = [], time.time(), ThreadPoolExecutor(WORKERS)
    for epoch in range(EPOCHS):
        order, total = rng.permutation(index), 0.0
        batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
        for rows in batches:
            x = torch.from_numpy(fit.get(rows))
            total += parallel_reconstruction_step(net, x, pool)
            optimizer.step()
        history.append(total / len(batches))
        if recipe == "v3":  # v1 used a constant learning rate
            scheduler.step(history[-1])
        if epoch % 10 == 9:
            print(f"{recipe} epoch {epoch + 1}: {history[-1]:.6f} ({time.time() - started:.0f}s)", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    save_file(net.state_dict(), RUNS / f"anomaly_{recipe}.safetensors")
    (RUNS / f"anomaly_{recipe}.json").write_text(json.dumps(
        {"recipe": recipe, "seed": SEED, "windows": len(index), "epochs": EPOCHS, "history": history}, indent=1))


if __name__ == "__main__":
    main()
