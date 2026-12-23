"""
Noise audit of every N-CMAPSS file (Amendment 2, Step B; section 4.2.1).

  python training/check_noise.py            every N-CMAPSS_*.h5 in NCMAPSS_DIR (default C:/Data/N-CMAPSS)

Development rows only: no *_test array is read, not even its shape. For each file it records the hash,
the development units, flight hours, flight classes, which health parameters change (to describe the
fault modes; they are never model inputs) and, for each of the 14 measured sensors:

  - white-noise sigma estimated within flights from the second difference x[t+1] - 2x[t] + x[t-1]:
    a robust SD (median absolute value / 0.6745) divided by sqrt(6), which equals sigma for white noise.
    Real fast changes in the signal also count, so the estimate is an upper limit on the noise.
  - the sigma that 65 dB would give, 10^(-65/20) x the sensor's RMS, and the ratio of the two.
  - the 99.5th percentile, used as a stand-in for the value at maximum power.

Writes reports/v3/noise_audit.json.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "v3" / "noise_audit.json"
FOLDER = Path(os.environ.get("NCMAPSS_DIR", "C:/Data/N-CMAPSS"))
CHUNK = 1_000_000
SNR_65_DB = 10 ** (-65 / 20)
SENSORS = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def names(f, group):
    return [x.decode() for x in np.ravel(f[f"{group}_var"][:])]


def audit(path):
    import h5py

    with h5py.File(path, "r") as f:
        if names(f, "X_s") != SENSORS:
            raise SystemExit(f"{path.name}: unexpected sensor names {names(f, 'X_s')}")
        n = f["A_dev"].shape[0]
        A = f["A_dev"][:]  # unit, cycle, flight class, health state
        key = A[:, 0] * 10_000 + A[:, 1]
        d2_abs, sum_sq, p995_parts = [], np.zeros(len(SENSORS)), []
        for lo in range(0, n, CHUNK):
            hi = min(n, lo + CHUNK)
            x = f["X_s_dev"][lo:hi]
            k = key[lo:hi]
            same = (k[2:] == k[1:-1]) & (k[1:-1] == k[:-2])
            d2_abs.append(np.abs(x[2:] - 2 * x[1:-1] + x[:-2])[same].astype(np.float32))
            sum_sq += (x ** 2).sum(axis=0)
            p995_parts.append(x[::10].astype(np.float32))
        sigma = np.median(np.concatenate(d2_abs), axis=0) / 0.6745 / np.sqrt(6)
        rms = np.sqrt(sum_sq / n)
        p995 = np.percentile(np.concatenate(p995_parts), 99.5, axis=0)
        health = f["T_dev"][::60]  # one row a minute is enough to see which parameters change
        changing = [name for name, column in zip(names(f, "T"), health.T) if np.ptp(column) > 1e-9]

    units = sorted(int(u) for u in np.unique(A[:, 0]))
    flights = np.unique(key)
    classes = {int(u): sorted(int(c) for c in np.unique(A[A[:, 0] == u, 2])) for u in units}
    target = SNR_65_DB * rms
    return {
        "file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path),
        "development_units": units, "development_flights": int(len(flights)),
        "development_flight_hours": round(n / 3600, 1), "flight_classes_by_unit": classes,
        "health_parameters_that_change": changing,
        "sensors": {s: {"noise_sigma_upper_limit": float(f"{sigma[i]:.4g}"), "sigma_at_65_db": float(f"{target[i]:.4g}"),
                        "ratio_to_65_db": round(float(sigma[i] / target[i]), 3), "rms": float(f"{rms[i]:.6g}"),
                        "p99_5": float(f"{p995[i]:.6g}")} for i, s in enumerate(SENSORS)},
    }


def verdict(ratios):
    if min(ratios) >= 0.8:
        return "noise at about the 65 dB level on every sensor"
    if max(ratios) < 0.6:
        return "no detectable white noise (every sensor well below 65 dB)"
    return "mixed: check sensor by sensor"


def main():
    files = sorted(FOLDER.glob("N-CMAPSS_*.h5"))
    if not files:
        raise SystemExit(f"no N-CMAPSS files in {FOLDER}; set NCMAPSS_DIR")
    out = {"method": " ".join(__doc__.split("\n\n")[2:4]).replace("\n", " "),"development_rows_only": True, "files": {}}
    for path in files:
        print(f"{path.name}...", flush=True)
        try:
            result = audit(path)
        except OSError as e:  # a damaged copy is recorded, not skipped silently
            out["files"][path.stem] = {"file": path.name, "bytes": path.stat().st_size, "unreadable": str(e)}
            print(f"  unreadable: {e}", flush=True)
            continue
        result["verdict"] = verdict([v["ratio_to_65_db"] for v in result["sensors"].values()])
        out["files"][path.stem] = result
        print(f"  {result['verdict']}; ratios {min(v['ratio_to_65_db'] for v in result['sensors'].values()):.3f}"
              f" to {max(v['ratio_to_65_db'] for v in result['sensors'].values()):.3f}; changing: "
              f"{result['health_parameters_that_change']}", flush=True)
    REPORT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    sys.exit(main())
