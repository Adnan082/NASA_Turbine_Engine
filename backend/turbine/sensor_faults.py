"""
In-flight sensor faults (docs/V3_SPEC.md, section 6.7): synthetic faults for testing, and the detector.

The detector compares each sensor with an estimate made from the flight conditions and the other
sensors. Rules catch missing and frozen readings first. A finding names the sensor, the fault type
and the second it was detected, or says "cannot tell" when no single sensor explains the change.
It assumes at most one faulty sensor per flight.
"""
import numpy as np

from .flight_data import CONDITIONS, SENSORS

KINDS = ("bias", "drift", "spike", "noise", "frozen", "missing")
FROZEN_LIMIT = 30  # seconds. Clean fit data never repeats a sensor value for more than 7 (flight_wear_check.json)
WINDOW = 60        # seconds of residuals averaged for the level and noise checks
CONFIRM = 600      # seconds after detection used to decide the fault type
MIN_CONFIDENCE = 0.5
STATISTICS = ("level", "spike", "noise")
C = len(CONDITIONS)


def inject(readings, sensor, kind, start, size, scale, rng):
    """
    One flight with one synthetic fault from row `start`. `size` is in standard deviations of the
    sensor over the fit engines (`scale`) and may be negative.
    """
    x, col = readings.astype(np.float64), C + sensor
    n, step = len(x) - start, size * scale[sensor]
    if kind == "bias":
        x[start:, col] += step
    elif kind == "drift":  # reaches `size` after ten minutes and keeps growing
        x[start:, col] += step * np.arange(n) / 600
    elif kind == "spike":  # five single-second spikes, ten times `size`, within ten minutes
        rows = start + rng.choice(min(n, 600), 5, replace=False)
        x[rows, col] += 10 * step * rng.choice([-1, 1], 5)
    elif kind == "noise":
        x[start:, col] += rng.normal(0, abs(step), n)
    elif kind == "frozen":
        x[start:, col] = x[start, col]
    elif kind == "missing":
        x[start:, col] = np.nan
    else:
        raise ValueError(f"unknown fault: {kind}")
    return x.astype(np.float32)


def _trailing(values, window, power=1):
    """Mean of values**power over the trailing window, for every row."""
    total = np.cumsum(np.nan_to_num(values) ** power, axis=0)
    total[window:] = total[window:] - total[:-window]
    count = np.minimum(np.arange(1, len(values) + 1), window)[:, None]
    return total / count


def rule_findings(readings):
    """Missing and frozen sensors: (second, sensor index, kind) for the earliest of each sensor."""
    sensors, found = readings[:, C:], []
    for i in range(len(SENSORS)):
        missing = np.flatnonzero(~np.isfinite(sensors[:, i]))
        if len(missing):
            found.append((int(missing[0]), i, "missing"))
        same = np.r_[False, sensors[1:, i] == sensors[:-1, i]]
        run = np.arange(len(same)) - np.maximum.accumulate(np.where(same, 0, np.arange(len(same))))
        frozen = np.flatnonzero(run + 1 >= FROZEN_LIMIT)
        if len(frozen):
            found.append((int(frozen[0]) - FROZEN_LIMIT + 1, i, "frozen"))
    return sorted(found)


def fault_shape(residual):
    """
    The type of a fault, from the faulty sensor's residual in the ten minutes after detection:
    a few large jumps (spike), scatter around zero (noise), or an offset that stays (bias) or grows (drift).
    """
    r = residual[np.isfinite(residual)]
    if len(r) < WINDOW:
        return "cannot tell"
    size = np.abs(r)
    if np.median(size) < 0.1 * size.max():
        return "spike"
    if abs(r.mean()) < 0.3 * r.std():
        return "noise"
    early, late = abs(r[:WINDOW].mean()), abs(r[-WINDOW:].mean())
    return "drift" if late > 2 * early else "bias"


class Detector:
    """
    `estimate(conditions, sensors, known)` returns standardised estimates of all 14 sensors, with the
    hidden sensors (known = 0) left out of every estimate. `sigma` is each sensor's usual error.
    """

    def __init__(self, estimate, mean, std, sigma, thresholds=None):
        self.estimate, self.thresholds = estimate, thresholds
        self.mean, self.std, self.sigma = (np.asarray(v, dtype=np.float64) for v in (mean, std, sigma))

    def residuals(self, readings, also_hidden=()):
        """Each sensor minus its estimate with that sensor hidden, in units of its usual error."""
        z = (readings - self.mean) / self.std
        cond, sens = z[:, :C], z[:, C:]
        usable = np.isfinite(sens)
        sens = np.where(usable, sens, 0)
        out = np.full(sens.shape, np.nan)
        for i in range(len(SENSORS)):
            if i in also_hidden:
                continue
            known = usable.copy()
            known[:, i] = False
            known[:, list(also_hidden)] = False
            out[:, i] = (sens[:, i] - self.estimate(cond, sens, known.astype(np.float32))[:, i]) / self.sigma[i]
        out[~usable] = np.nan
        return out

    def statistics(self, residual):
        """Level: trailing mean. Spike: size of one second. Noise: trailing spread of the change per second."""
        change = np.r_[np.zeros((1, residual.shape[1])), np.diff(residual, axis=0)]
        mean_change = _trailing(change, WINDOW)
        noise = np.sqrt(np.maximum(_trailing(change, WINDOW, 2) - mean_change ** 2, 0))
        return {"level": np.abs(_trailing(residual, WINDOW)), "spike": np.abs(np.nan_to_num(residual)),
                "noise": noise}

    def isolate(self, readings, start):
        """Which single hidden sensor leaves the others agreeing best, around `start`."""
        rows = readings[max(start - WINDOW, 0):start + WINDOW]
        scores = np.array([np.nanmean(np.minimum(self.residuals(rows, also_hidden=(j,)), 1e3) ** 2)
                           for j in range(len(SENSORS))])
        order = np.argsort(scores)
        best, second = scores[order[0]], scores[order[1]]
        confidence = float(1 - best / second) if second > 0 else 0.0
        explained = best < self.thresholds["explained"]
        return int(order[0]), confidence, bool(explained)

    def detect(self, readings, residual=None, warmup=0):
        """
        The first fault in one flight, or None. With `warmup` > 0 the model's statistics make no decision
        in the first `warmup` rows, while the trailing window fills; the missing and frozen rules still
        apply from the first row. The frozen v3.1 detector used warmup=0 (Amendment 2, F8).
        """
        rules = rule_findings(readings)
        residual = self.residuals(readings) if residual is None else residual
        stats = self.statistics(residual)
        first, fired = len(readings), None
        for name in STATISTICS:
            rows, cols = np.nonzero(stats[name][warmup:] > self.thresholds[name])
            rows = rows + warmup
            if len(rows) and rows[0] < first:
                first, fired = int(rows[0]), (name, int(cols[0]))
        if rules and rules[0][0] <= first:
            second, sensor, kind = rules[0]
            return {"sensor": SENSORS[sensor], "type": kind, "detected_at": second, "confidence": 1.0,
                    "method": "rule"}
        if fired is None:
            return None
        sensor, confidence, explained = self.isolate(readings, first)
        kind = fault_shape(residual[first:first + CONFIRM, sensor])
        if not explained or confidence < MIN_CONFIDENCE:
            return {"sensor": "cannot tell", "type": "cannot tell", "detected_at": first,
                    "confidence": confidence, "method": "model", "suspect": SENSORS[sensor]}
        return {"sensor": SENSORS[sensor], "type": kind, "detected_at": first, "confidence": confidence,
                "method": "model"}
