"""
Train the CNN-BiLSTM on fit engines only.

  --recipe v3  early stopping on validation_select. One in five short-history
               windows is included, because serving starts at an engine's first cycle.
  --recipe v1  100 epochs with no validation and full windows only, as v1 was trained.

Hyperparameters are inherited from v1's search over all 709 engines (section 6.4).
Progress is saved every epoch, so an interrupted run continues where it stopped.

Usage: python training/train_rul.py --seed 0 [--recipe v1] [--fraction 0.5]
"""
import argparse
import json
import time

import numpy as np
import torch
from safetensors.torch import save_file

from common import RUNS, WINDOW, fit_transform, windows_and_target
from fast_step import ParallelStep
from turbine.models import RUL_LR, RUL_PARAMS, RULNet, predict_rul

BATCH = 256
MAX_EPOCHS = {"v3": 30, "v1": 100}
STOP_PATIENCE = 6


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, required=True)
    args.add_argument("--recipe", choices=["v3", "v1"], default="v3")
    args.add_argument("--fraction", type=float, default=1.0)
    args = args.parse_args()
    name = f"rul_{args.recipe}_seed{args.seed}" + (f"_frac{args.fraction}" if args.fraction < 1 else "")
    RUNS.mkdir(parents=True, exist_ok=True)
    checkpoint = RUNS / f"{name}.ckpt"

    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    torch.set_flush_denormal(True)

    transform = fit_transform()
    fit = windows_and_target(transform, "fit", args.fraction, args.seed)
    cycle = fit.rows["cycle"].to_numpy()
    full = cycle >= WINDOW
    index = np.flatnonzero(full if args.recipe == "v1" else full | (cycle % 5 == 1))
    target = torch.tensor(fit.rows["rul"].to_numpy(), dtype=torch.float32)
    val = windows_and_target(transform, "validation_select") if args.recipe == "v3" else None

    net = RULNet(**RUL_PARAMS)
    step = ParallelStep(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=RUL_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5 if args.recipe == "v1" else 2, factor=0.5)
    history, best, best_state = [], float("inf"), None

    if checkpoint.exists():  # written by this script, so trusted
        saved = torch.load(checkpoint, weights_only=False)
        net.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best, best_state = saved["history"], saved["best"], saved["best_state"]
        rng.set_state(saved["numpy"])
        torch.set_rng_state(saved["torch"])

    def finished():
        if len(history) >= MAX_EPOCHS[args.recipe]:
            return True
        if val is None or not history:
            return False
        scores = [h["val_rmse"] for h in history]
        return len(scores) - 1 - int(np.argmin(scores)) >= STOP_PATIENCE

    print(f"{name}: {len(index)} windows, starting at epoch {len(history) + 1}", flush=True)
    while not finished():
        started, total = time.time(), 0.0
        net.train()
        order = rng.permutation(index)
        batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
        for rows in batches:
            total += step.backward(torch.from_numpy(fit.get(rows)), target[rows])
            optimizer.step()
        record = {"train_mse": total / len(batches)}
        if val is not None:
            error = predict_rul([net], val, np.arange(len(val))) - val.rows["rul"].to_numpy()
            record["val_rmse"] = float(np.sqrt(np.mean(error ** 2)))
            record["val_mae"] = float(np.abs(error).mean())
        score = record.get("val_rmse", record["train_mse"])
        scheduler.step(score)
        if val is None or score < best:
            best, best_state = score, {k: v.clone() for k, v in net.state_dict().items()}
        record["seconds"] = round(time.time() - started, 1)
        history.append(record)
        print(f"{name} epoch {len(history)}: {record}", flush=True)
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history, "best": best,
                    "best_state": best_state, "numpy": rng.get_state(), "torch": torch.get_rng_state()}, temporary)
        temporary.replace(checkpoint)

    save_file(best_state, RUNS / f"{name}.safetensors")
    (RUNS / f"{name}.json").write_text(json.dumps(
        {"name": name, "recipe": args.recipe, "seed": args.seed, "fraction": args.fraction,
         "windows": len(index), "history": history}, indent=1), encoding="utf-8")
    print(f"{name}: done after {len(history)} epochs", flush=True)


if __name__ == "__main__":
    main()
