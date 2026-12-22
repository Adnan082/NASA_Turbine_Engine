"""
Measurement noise, synthetic sensor faults and the false-alarm budget for the paper protocol
(docs/paper_protocol.md; Amendment 2, Step B). Replaces `sensor_faults.inject` for new work; the frozen
v3.1 detector keeps its own injector so its recorded results still mean what they say.

Noise has a fixed sigma per sensor, as in Kobayashi & Simon (NASA/TM-2004-213203): a fraction of the
sensor's value at maximum power (0.75% temperatures, 0.5% pressures, 0.25% shaft speeds). They give no value
for fuel flow; 1% is an assumption. N-CMAPSS has no maximum-power point, so the 99.5th percentile of the
development rows stands in for it (reports/v3/noise_audit.json).

Fault sizes are absolute, stated as multiples of that 1x noise sigma ("noise sigma") or as a percentage of
the maximum-power value, so the same fault is the same size at every noise level (R16).
"""
import json
from pathlib import Path

import numpy as np

from .flight_data import CONDITIONS, SENSORS

AUDIT = Path(__file__).resolve().parents[2] / "reports" / "v3" / "noise_audit.json"
DEVELOPMENT_FILES = ("N-CMAPSS_DS01-005", "N-CMAPSS_DS02-006", "N-CMAPSS_DS03-012", "N-CMAPSS_DS05", "N-CMAPSS_DS06")

C = len(CONDITIONS)
SENSOR_CLASS = {**{s: "temperature" for s in ("T24", "T30", "T48", "T50")},
                **{s: "pressure" for s in ("P15", "P2", "P21", "P24", "Ps30", "P40", "P50")},
                "Nf": "speed", "Nc": "speed", "Wf": "fuel_flow"}
NOISE_FRACTION = {"temperature": 0.0075, "pressure": 0.005, "speed": 0.0025, "fuel_flow": 0.01}
ASSUMED = {"fuel_flow": "Kobayashi & Simon give no fuel-flow noise; 1% is an assumption"}
NOISE_LEVELS = ("none", "65dB", 0.5, 1.0, 2.0)  # multiples of the Kobayashi sigma, plus N-CMAPSS's 65 dB
SNR_65_DB = 10 ** (-65 / 20)

KINDS = ("bias", "drift", "spike", "noise", "stuck", "missing")
SIZES = {"noise_sigma": (0.5, 1, 2, 3, 5), "percent": (0.5, 1, 2, 3, 5)}
DRIFT_SECONDS = 600  # a drift reaches its size after ten minutes and keeps growing
SPIKES = 5           # single-second spikes, within the first ten minutes of the fault


def reference(audit_file=AUDIT):
    """Maximum-power stand-in (99.5th percentile) and RMS per sensor: medians over the development files only."""
    files = json.loads(Path(audit_file).read_text(encoding="utf-8"))["files"]
    pick = lambda key: np.array([np.median([files[f]["sensors"][s][key] for f in DEVELOPMENT_FILES]) for s in SENSORS])
    return {"max_power": pick("p99_5"), "rms": pick("rms")}


def unit_sigma(max_power):
    """The 1x Kobayashi noise sigma of each sensor, in its own units."""
    return np.array([NOISE_FRACTION[SENSOR_CLASS[s]] * max_power[i] for i, s in enumerate(SENSORS)], dtype=np.float64)


def noise_sigma(level, max_power, rms):
    """Noise sigma per sensor for one of NOISE_LEVELS."""
    if level == "none":
        return np.zeros(len(SENSORS))
    if level == "65dB":
        return SNR_65_DB * np.asarray(rms, dtype=np.float64)
    if level not in NOISE_LEVELS:
        raise ValueError(f"unknown noise level: {level}")
    return float(level) * unit_sigma(max_power)


def add_noise(readings, sigma, rng):
    """Zero-mean Gaussian noise on the 14 sensors only; the flight conditions are recorded data already."""
    x = readings.astype(np.float64)
    x[:, C:] += rng.normal(0.0, 1.0, (len(x), len(SENSORS))) * np.asarray(sigma)
    return x.astype(np.float32)


def magnitude(size, unit, sensor, max_power):
    """A fault size in the sensor's own units."""
    if unit == "noise_sigma":
        return float(size * unit_sigma(max_power)[sensor])
    if unit == "percent":
        return float(size / 100 * max_power[sensor])
    raise ValueError(f"unknown size unit: {unit}")


def describe(amount, sensor, max_power, spread):
    """One fault size three ways (R16): noise sigma, % of the maximum-power value, the sensor's spread."""
    return {"noise_sigma": round(amount / unit_sigma(max_power)[sensor], 3),
            "percent_of_max_power": round(100 * amount / max_power[sensor], 3),
            "spread_sd": round(amount / spread[sensor], 4)}


def inject(readings, sensor, kind, start, amount, rng):
    """One fault on one sensor from row `start`. `amount` is in the sensor's units and may be negative."""
    x, col = readings.astype(np.float64), C + sensor
    n = len(x) - start
    if kind == "bias":
        x[start:, col] += amount
    elif kind == "drift":
        x[start:, col] += amount * np.arange(n) / DRIFT_SECONDS
    elif kind == "spike":
        rows = start + rng.choice(min(n, DRIFT_SECONDS), min(SPIKES, n), replace=False)
        x[rows, col] += abs(amount) * rng.choice([-1, 1], len(rows))
    elif kind == "noise":
        x[start:, col] += rng.normal(0, abs(amount), n)
    elif kind == "stuck":
        x[start:, col] = x[start, col]
    elif kind == "missing":
        x[start:, col] = np.nan
    else:
        raise ValueError(f"unknown fault: {kind}")
    return x.astype(np.float32)


def alarms_per_flight_hour(alarms, seconds):
    """
    False-alarm episodes per engine flight hour, from one flag and one length in seconds per fault-free flight.
    Alarms within one flight count as one episode (docs/paper_protocol.md, section 5).
    """
    return float(np.sum(alarms) / (np.sum(seconds) / 3600))


def threshold_for_budget(flight_max, seconds, budget):
    """
    The lowest threshold whose alarms (flight_max > threshold) stay within `budget` false alarms per
    flight hour on these clean flights.
    """
    flight_max = np.asarray(flight_max, dtype=np.float64)
    allowed = int(np.floor(budget * np.sum(seconds) / 3600))
    ordered = np.sort(flight_max)[::-1]
    return float(ordered[allowed]) if allowed < len(ordered) else float(ordered[-1]) - 1e-9
