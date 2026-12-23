"""
Calibrate and score the in-flight sensor-fault detector (docs/V3_SPEC.md, section 6.7).

  python training/evaluate_flight.py            validation engines 10 and 20: choose, calibrate, score,
                                                and write models/v3/flight-v3.1.0
  python training/evaluate_flight.py --test     test engines 11, 14 and 15, once, after the freeze

Rules fixed before any validation result was seen:
  Estimator   lowest mean error on validation; a single network unless averaging three is 2% better
  Thresholds  each of the three statistics may raise a false alarm on at most 5%/3 of clean
              validation flights, so about 5% of flights in all
  Explained   a single sensor explains a change if hiding it leaves the others within three times
              the 95th percentile of clean agreement
Faults are synthetic: one per flight, at a random sensor, type, size and start.
"""
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import REPORTS, ROOT, RUNS
from turbine import flight_data as fd
from turbine.freeze import file_sha256
from turbine.sensor_faults import KINDS, STATISTICS, Detector, inject

TEST = "--test" in sys.argv
BUNDLE = ROOT / "models" / "v3" / "flight-v3.1.0"
OUTPUT = REPORTS / ("flight_test.json" if TEST else "flight_validation.json")
SIZES = (0.01, 0.03, 0.1)  # standard deviations of the sensor over the fit engines
FAULTS_PER_FLIGHT, SEED, WORKERS = 2, 20261222, 3
FALSE_ALARM = 0.05


def _start(detector_args):
    global detector, readings, starts
    import torch
    torch.set_num_threads(1)
    from turbine.flight_model import load_detector, SensorEstimator  # noqa: F401
    detector = _build(*detector_args)
    split = "test" if TEST else "validation"
    readings, starts = fd.load_readings(split), fd.flight_starts(fd.load_labels(split))


def _build(files, params, mean, std, sigma, thresholds):
    import torch
    from safetensors.torch import load_file
    from turbine.flight_model import SensorEstimator

    nets = []
    for f in files:
        net = SensorEstimator(**params)
        net.load_state_dict(load_file(f))
        nets.append(net.eval())

    @torch.no_grad()
    def estimate(c, s, k):
        c, s, k = (torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in (c, s, k))
        return torch.stack([n(c, s, k) for n in nets]).mean(dim=0).numpy()
    return Detector(estimate, mean, std, sigma, thresholds)


def _clean(flight):
    """Largest value of each statistic, and the agreement when the best sensor is hidden at a random second."""
    x = readings[starts[flight]:starts[flight + 1]]
    residual = detector.residuals(x)
    stats = detector.statistics(residual)
    agreement = float("nan")
    if not TEST:  # only used to calibrate, on validation flights, which are all longer than 20 minutes
        rng = np.random.default_rng([SEED, flight])
        at = int(rng.integers(600, len(x) - 600))
        rows = x[at - 60:at + 60]
        agreement = min(np.nanmean(np.minimum(detector.residuals(rows, also_hidden=(j,)), 1e3) ** 2) for j in range(14))
    found = detector.detect(x, residual) if detector.thresholds else None
    return {name: float(np.nanmax(v)) for name, v in stats.items()} | {"agreement": float(agreement), "finding": found}


def _faulty(task):
    flight, k = task
    x = readings[starts[flight]:starts[flight + 1]]
    rng = np.random.default_rng([SEED, flight, k, int(TEST)])
    sensor, kind = int(rng.integers(14)), str(rng.choice(KINDS))
    size = float(rng.choice(SIZES) * rng.choice([-1, 1]))
    # Flights under 40 minutes have no room for the usual window, so their fault starts in the second quarter
    start = int(rng.integers(600, len(x) - 1800) if len(x) > 2400 else rng.integers(len(x) // 4, len(x) // 2))
    found = detector.detect(inject(x, sensor, kind, start, size, detector.std[4:], rng))
    return {"flight": flight, "sensor": fd.SENSORS[sensor], "type": kind, "size": abs(size), "start": start,
            "finding": found}


def run(function, tasks, args):
    with ProcessPoolExecutor(WORKERS, initializer=_start, initargs=(args,)) as pool:
        return list(pool.map(function, tasks, chunksize=4))


def summarise(rows):
    if not rows:
        return {"faults": 0}
    found = [r for r in rows if r["finding"] and r["finding"]["detected_at"] >= r["start"]]
    named = [r for r in found if r["finding"]["sensor"] == r["sensor"]]
    return {"faults": len(rows), "detected": round(len(found) / len(rows), 3),
            "correct_sensor": round(len(named) / len(rows), 3),
            "correct_type_when_sensor_correct": round(np.mean([r["finding"]["type"] == r["type"] for r in named]), 3) if named else None,
            "cannot_tell": round(np.mean([r["finding"]["sensor"] == "cannot tell" for r in found]), 3) if found else None,
            "alarm_before_the_fault": int(sum(1 for r in rows if r["finding"] and r["finding"]["detected_at"] < r["start"])),
            "median_delay_seconds": float(np.median([r["finding"]["detected_at"] - r["start"] for r in found])) if found else None}


def score(clean, faulty, health):
    alarms = [c["finding"] is not None for c in clean]
    worn = np.array([not health[f] for f in range(len(clean))])
    for r in faulty:
        r["worn"] = bool(worn[r["flight"]])
    return {
        "flights": len(clean), "worn_flights": int(worn.sum()),
        "false_alarms_per_flight": {"all": round(float(np.mean(alarms)), 4),
                                    "healthy": round(float(np.mean(np.array(alarms)[~worn])), 4) if (~worn).any() else None,
                                    "worn": round(float(np.mean(np.array(alarms)[worn])), 4) if worn.any() else None},
        "false_alarm_findings": [c["finding"] for c in clean if c["finding"]],
        "faults": summarise(faulty),
        "by_type": {k: summarise([r for r in faulty if r["type"] == k]) for k in KINDS},
        "by_size": {str(s): summarise([r for r in faulty if r["size"] == s and r["type"] not in ("frozen", "missing")]) for s in SIZES},
        "by_health": {"healthy": summarise([r for r in faulty if not r["worn"]]),
                      "worn": summarise([r for r in faulty if r["worn"]])},
    }


def flight_health(split):
    labels = fd.load_labels(split)
    return [bool(labels["healthy"][s]) for s in fd.flight_starts(labels)[:-1]]


def validation():
    runs = sorted(RUNS.glob("flight_estimator_seed*.json"))
    records = [json.loads(p.read_text()) for p in runs]
    if any(r["smoke_test"] for r in records) or len(records) != 3:
        raise SystemExit("Need the three Colab runs in training/runs")
    files = [str(p.with_suffix(".safetensors")) for p in runs]
    base = records[0]
    labels = fd.load_labels("validation")
    starts = fd.flight_starts(labels)
    sample = fd.load_readings("validation")[::10]

    def error(chosen):
        d = _build(chosen, base["params"], base["mean"], base["std"], np.ones(14), None)
        r = d.residuals(sample)
        return np.sqrt(np.nanmean(r ** 2, axis=0))
    errors = {f"seed{i}": error([f]) for i, f in enumerate(files)} | {"mean_of_3": error(files)}
    best_single = min((k for k in errors if k != "mean_of_3"), key=lambda k: errors[k].mean())
    chosen = "mean_of_3" if errors["mean_of_3"].mean() < 0.98 * errors[best_single].mean() else best_single
    kept = files if chosen == "mean_of_3" else [files[int(best_single[-1])]]
    sigma = errors[chosen]
    print("Estimator:", {k: round(float(v.mean()), 5) for k, v in errors.items()}, "->", chosen, flush=True)

    args = (kept, base["params"], base["mean"], base["std"], sigma.tolist(), None)
    clean = run(_clean, range(len(starts) - 1), args)
    thresholds = {s: float(np.quantile([c[s] for c in clean], 1 - FALSE_ALARM / len(STATISTICS), method="higher"))
                  for s in STATISTICS}
    thresholds["explained"] = 3 * float(np.quantile([c["agreement"] for c in clean], 0.95))
    print("Thresholds:", thresholds, flush=True)
    args = args[:-1] + (thresholds,)
    clean = run(_clean, range(len(starts) - 1), args)
    faulty = run(_faulty, [(f, k) for f in range(len(starts) - 1) for k in range(FAULTS_PER_FLIGHT)], args)
    report = {"split": "validation", "engines": list(fd.SPLITS["validation"]),
              "purpose": "Calibration and scoring on the same engines; thresholds were set on clean flights only.",
              "estimator_error_by_sensor": {k: dict(zip(fd.SENSORS, np.round(v, 5).tolist())) for k, v in errors.items()},
              "estimator": chosen, "thresholds": thresholds, "sizes_in_sd": SIZES,
              **score(clean, faulty, flight_health("validation"))}

    if BUNDLE.exists():
        raise SystemExit(f"{BUNDLE} already exists. Bundles are never overwritten")
    BUNDLE.mkdir(parents=True)
    names = {}
    for f in kept:
        name = "estimator_" + f.rsplit("seed", 1)[1].replace(".safetensors", "") + ".safetensors"
        shutil.copyfile(f, BUNDLE / name)
        names[name] = file_sha256(BUNDLE / name)
    spec = {"bundle_id": BUNDLE.name, "source_sha256": fd.FILE_SHA256, "params": base["params"], "files": names,
            "mean": base["mean"], "std": base["std"], "sigma": sigma.tolist(), "thresholds": thresholds,
            "conditions": fd.CONDITIONS, "sensors": fd.SENSORS}
    (BUNDLE / "detector.json").write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8", newline="\n")
    return report


def test():
    fd.verify_freeze()
    if OUTPUT.exists():
        raise SystemExit("The test engines were already scored. They may be scored only once.")
    spec = json.loads((BUNDLE / "detector.json").read_text(encoding="utf-8"))
    from turbine.flight_model import load_detector
    load_detector(BUNDLE)  # checks every hash
    args = ([str(BUNDLE / n) for n in spec["files"]], spec["params"], spec["mean"], spec["std"], spec["sigma"],
            spec["thresholds"])
    labels = fd.load_labels("test")
    starts = fd.flight_starts(labels)
    clean = run(_clean, range(len(starts) - 1), args)
    faulty = run(_faulty, [(f, k) for f in range(len(starts) - 1) for k in range(FAULTS_PER_FLIGHT)], args)
    unit = labels["unit"][starts[:-1]]
    report = {"split": "test", "engines": list(fd.SPLITS["test"]), "freeze": json.loads(fd.FREEZE_FILE.read_text()),
              "note": "Three engines: read these as case studies, not rates.",
              **score(clean, faulty, flight_health("test")),
              "by_engine": {int(u): summarise([r for r in faulty if unit[r["flight"]] == u]) for u in fd.SPLITS["test"]}}
    return report


if __name__ == "__main__":
    report = test() if TEST else validation()
    OUTPUT.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("false_alarm_findings", "estimator_error_by_sensor")}, indent=1))
