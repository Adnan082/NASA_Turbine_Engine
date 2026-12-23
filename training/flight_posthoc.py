"""
Intervals and fault sizes for the frozen sensor-fault detector (Amendment 2, Step A, tasks 4 and 6).

  python training/flight_posthoc.py

Reads only committed reports and models/v3/flight-v3.1.0/detector.json. Nothing is rescored and no
flight data is opened. The scoring script kept totals, not one record per fault, so counts are
rebuilt from the stored rates and the intervals are exact binomial (Clopper-Pearson) ones. They treat
flights as independent, which they are not: all come from 2 (validation) or 3 (test) engines, so the
true uncertainty is larger. The test file also has per-engine totals, so a 3-engine bootstrap is given.
Writes reports/v3/flight_intervals.json and reports/v3/fault_sizes.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from turbine.flight_data import CONDITIONS, SENSORS  # noqa: E402

REPORTS = ROOT / "reports" / "v3"
DETECTOR = ROOT / "models" / "v3" / "flight-v3.1.0" / "detector.json"
SIZES = (0.01, 0.03, 0.1)  # as in training/evaluate_flight.py
SNR_65_DB = 10 ** (-65 / 20)  # noise sigma / signal RMS, as in the project's noise measurement
SEED = 20261222


def exact(k, n):
    """Two-sided 95% Clopper-Pearson interval for k of n."""
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return {"count": int(k), "of": int(n), "rate": round(k / n, 4), "low_95": round(float(lo), 4), "high_95": round(float(hi), 4)}


def counts(summary):
    """Rebuild counts from the stored rates (3 decimals), checking they add up."""
    n = summary["faults"]
    detected = round(summary["detected"] * n)
    correct = round(summary["correct_sensor"] * n)
    cannot_tell = round(summary["cannot_tell"] * detected)
    wrong = detected - correct - cannot_tell
    if wrong < 0:
        raise SystemExit("stored rates do not add up")
    return n, detected, correct, cannot_tell, wrong


def fault_block(summary):
    n, detected, correct, cannot_tell, wrong = counts(summary)
    return {"detected": exact(detected, n), "correct_sensor": exact(correct, n),
            "cannot_tell_of_detected": exact(cannot_tell, detected),
            "wrong_sensor_of_detected": exact(wrong, detected),
            "wrong_sensor_of_named": exact(wrong, detected - cannot_tell)}


def false_alarms(report):
    flights, worn = report["flights"], report["worn_flights"]
    rates = report["false_alarms_per_flight"]
    out = {"all": exact(round(rates["all"] * flights), flights),
           "healthy_flights": exact(round(rates["healthy"] * (flights - worn)), flights - worn),
           "worn_flights": exact(round(rates["worn"] * worn), worn)}
    p = out["all"]
    out["chance_of_one_or_more_in_20_flights"] = {
        k: round(1 - (1 - p[k]) ** 20, 3) for k in ("rate", "low_95", "high_95")}
    return out


def engine_bootstrap(by_engine, rng, resamples=2000):
    """Resample the 3 test engines. With 3 engines this is a rough guide only."""
    engines = sorted(by_engine)
    n = np.array([by_engine[e]["faults"] for e in engines], float)
    out = {"engines": len(engines), "possible_resamples": 10}
    for key in ("detected", "correct_sensor"):
        k = np.array([round(by_engine[e][key] * by_engine[e]["faults"]) for e in engines], float)
        w = rng.multinomial(len(engines), np.full(len(engines), 1 / len(engines)), size=resamples)
        rate = (w @ k) / (w @ n)
        out[key] = {"rate": round(float(k.sum() / n.sum()), 4),
                    "low_95": round(float(np.percentile(rate, 2.5)), 4), "high_95": round(float(np.percentile(rate, 97.5)), 4)}
    return out


def fault_sizes():
    d = json.loads(DETECTOR.read_text(encoding="utf-8"))
    c = len(CONDITIONS)
    mean, std, sigma = np.array(d["mean"][c:]), np.array(d["std"][c:]), np.array(d["sigma"])
    rms = np.sqrt(mean ** 2 + std ** 2)
    table = {}
    for i, s in enumerate(SENSORS):
        table[s] = {"mean_reading": round(float(mean[i]), 4), "spread_sd": round(float(std[i]), 4),
                    "estimator_error_in_sd": round(float(sigma[i]), 5),
                    "sizes": {str(z): {"in_spread_sd": z,
                                       "percent_of_mean_reading": round(float(100 * z * std[i] / mean[i]), 4),
                                       "in_65db_noise_sigma": round(float(z * std[i] / (SNR_65_DB * rms[i])), 2),
                                       "in_estimator_error_sigma": round(float(z / sigma[i]), 1)} for z in SIZES}}
    pct = {str(z): [v["sizes"][str(z)]["percent_of_mean_reading"] for v in table.values()] for z in SIZES}
    return {
        "note": ("Sizes from the frozen detector's scaling (mean and SD of each sensor over fit engines 2, 5, 16, 18 of "
                 "DS02, every second of every flight, so the SD includes the change across the flight profile). "
                 "% of reading uses the whole-flight mean, so it is larger at low-power points and smaller at high "
                 "power. 65 dB noise sigma is 10^(-65/20) times the signal RMS; DS02 itself has no detectable noise, "
                 "so these results are noise-free. No fault was rescored."),
        "how_each_type_uses_the_size": {"bias": "a step of the size", "drift": "reaches the size after 10 minutes and keeps growing",
                                        "spike": "five single-second spikes of 10 times the size", "noise": "added noise with SD equal to the size",
                                        "frozen": "size not used", "missing": "size not used"},
        "percent_of_mean_reading_range": {z: {"min": round(min(v), 4), "max": round(max(v), 4)} for z, v in pct.items()},
        "published_range_for_comparison": "Smallest isolable biases in Kobayashi & Simon (NASA/TM-2004-213203): 1.6% to 6.7% of the maximum-power value",
        "sensors": table}


def main():
    rng = np.random.default_rng(SEED)
    out = {"note": __doc__.split("\n\n")[1].strip().replace("\n", " "), "status": "noise-free data (DS02)"}
    for split in ("validation", "test"):
        r = json.loads((REPORTS / f"flight_{split}.json").read_text(encoding="utf-8"))
        block = {"engines": r["engines"], "flights": r["flights"], "false_alarms_per_flight": false_alarms(r),
                 "faults": fault_block(r["faults"]),
                 "by_size": {s: fault_block(v) for s, v in r["by_size"].items()},
                 "by_type": {t: fault_block(v) for t, v in r["by_type"].items()}}
        if split == "validation":
            block["warning"] = "Thresholds were set and scored on these same two engines; only the test result counts."
        if "by_engine" in r:
            block["engine_bootstrap"] = engine_bootstrap(r["by_engine"], rng)
        alarms_at_start = sum(1 for f in r["false_alarm_findings"] if f["detected_at"] < 60)
        block["false_alarms_in_first_60_seconds"] = {
            "count": alarms_at_start, "of": len(r["false_alarm_findings"]),
            "cause": "start-up artefact: the trailing 60-second window holds too few readings (Amendment 2, F8)"}
        out[split] = block
    for name, report in {"flight_intervals": out, "fault_sizes": fault_sizes()}.items():
        path = REPORTS / f"{name}.json"
        path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {path}")
    t = out["test"]
    print("test false alarms", t["false_alarms_per_flight"]["all"], t["false_alarms_per_flight"]["chance_of_one_or_more_in_20_flights"])
    print("test wrong sensor", t["faults"]["wrong_sensor_of_named"], "bootstrap", t["engine_bootstrap"])
    print("start-up", t["false_alarms_in_first_60_seconds"])


if __name__ == "__main__":
    main()
