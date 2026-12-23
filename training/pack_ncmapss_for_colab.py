"""
Pack ncmapss_pack.zip for training/colab_ncmapss.ipynb (docs/paper_protocol.md; Amendment 2, Step C).

Holds the development rows of the five development files, the engine folds, the noise sigma of every
noise level in each sensor's units, and the training code. No sealed file and no test array is read.
Written beside the data in NCMAPSS_DIR, outside the repository.

  python training/pack_ncmapss_for_colab.py           the full pack (about 2 GB)
  python training/pack_ncmapss_for_colab.py --tiny    every 40th flight, for a quick local check
"""
import json
import sys
import zipfile

import numpy as np

from common import ROOT
from turbine import fault_protocol as fp
from turbine import ncmapss as nc

TINY = "--tiny" in sys.argv


def main():
    parts, engines = [], []
    for index, name in enumerate(nc.DEVELOPMENT_FILES):
        readings, labels = nc.load_development(name)
        flight = labels["unit"].astype(np.int64) * 10_000 + labels["cycle"]
        keep = np.isin(flight, np.unique(flight)[::40]) if TINY else slice(None)
        parts.append({"readings": readings[keep], "file_index": np.full(len(readings), index, np.int8)[keep],
                      **{k: v[keep] for k, v in labels.items()}})
        engines += [(name, int(u)) for u in np.unique(labels["unit"])]
        print(f"{name}: {len(readings[keep]):,} rows", flush=True)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    folds = nc.make_folds(engines)
    table = np.full((len(nc.DEVELOPMENT_FILES), int(data["unit"].max()) + 1), -1, np.int8)
    for (name, unit), k in folds.items():
        table[nc.DEVELOPMENT_FILES.index(name), unit] = k
    data["fold"] = table[data["file_index"], data["unit"]]
    assert (data["fold"] >= 0).all()

    ref = fp.reference()
    meta = {
        "files": list(nc.DEVELOPMENT_FILES), "conditions": nc.CONDITIONS, "sensors": nc.SENSORS,
        "folds": {f"{f}:{u}": k for (f, u), k in folds.items()}, "fold_seed": nc.FOLD_SEED,
        "noise_levels": [str(level) for level in fp.NOISE_LEVELS],
        "noise_sigma": {str(level): fp.noise_sigma(level, ref["max_power"], ref["rms"]).tolist() for level in fp.NOISE_LEVELS},
        "max_power": ref["max_power"].tolist(), "rms": ref["rms"].tolist(), "tiny": TINY,
        "note": "Development rows only (docs/paper_protocol.md). Simulated data, not for flight use.",
    }
    out = nc.folder() / ("ncmapss_pack_tiny.zip" if TINY else "ncmapss_pack.zip")
    npz = out.with_suffix(".npz")
    np.savez(npz, **data)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(npz, "ncmapss_data.npz")
        z.writestr("ncmapss_meta.json", json.dumps(meta, indent=1))
        z.write(ROOT / "backend" / "turbine" / "flight_model.py", "flight_model.py")
        z.write(ROOT / "training" / "train_ncmapss_gpu.py", "train_ncmapss_gpu.py")
    npz.unlink()
    print({k: (v.shape, str(v.dtype)) for k, v in data.items()})
    print(f"{out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
