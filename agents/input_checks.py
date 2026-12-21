"""Checks a sensor window before any model sees it (rule R3)."""
import numpy as np

WINDOW_SHAPE = (50, 16)


def is_known_regime(condition, known_regimes):
    try:
        return condition in known_regimes
    except TypeError:  # unhashable, so certainly not a regime label
        return False


def check_window(window, condition, known_regimes):
    """Return reason codes. An empty list means the window can be scored."""
    reasons = []
    try:
        values = np.asarray(window, dtype=float)  # None becomes NaN
    except (TypeError, ValueError):
        reasons.append("NON_NUMERIC_INPUT")
    else:
        if values.shape != WINDOW_SHAPE:
            reasons.append("WRONG_SHAPE")
        elif not np.isfinite(values).all():
            reasons.append("MISSING_SENSOR")

    if not is_known_regime(condition, known_regimes):
        reasons.append("UNKNOWN_REGIME")
    return reasons
