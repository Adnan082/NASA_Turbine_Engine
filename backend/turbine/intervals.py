"""Split conformal prediction intervals, with a fixed or an adaptive width."""
import numpy as np

MAX_RUL = 125.0
KNOTS = list(range(0, 126, 5))
BANDWIDTH = 10.0


def fit_scale(predicted, actual):
    """Typical error at each predicted RUL, smoothed so there are no bands to fall between."""
    error = np.abs(predicted - actual)
    scale = []
    for knot in KNOTS:
        weight = np.exp(-0.5 * ((predicted - knot) / BANDWIDTH) ** 2)
        scale.append(float(np.average(error, weights=weight)))
    return {"knots": KNOTS, "scale": np.maximum(scale, 1.0).round(4).tolist()}


def _scale(predicted, spec):
    if spec["method"] == "split_conformal":
        return np.ones_like(np.asarray(predicted, float))
    return np.interp(predicted, spec["knots"], spec["scale"])


def calibrate(predicted, actual, alpha=0.10, scale=None):
    """The ceil((n+1)(1-alpha))-th smallest score, one score per calibration engine."""
    spec = {"method": "split_conformal"} if scale is None else {"method": "scaled_conformal", **scale}
    score = np.sort(np.abs(predicted - actual) / _scale(predicted, spec))
    rank = int(np.ceil((len(score) + 1) * (1 - alpha)))
    if rank > len(score):
        raise ValueError("too few calibration engines for this level")
    return {**spec, "alpha": alpha, "half_width": float(score[rank - 1])}


def interval(predicted, spec):
    """Lower and upper bounds, never narrower than the prediction itself."""
    half = spec["half_width"] * _scale(predicted, spec)
    return np.clip(predicted - half, 0, MAX_RUL), np.clip(predicted + half, 0, MAX_RUL)
