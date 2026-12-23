"""The in-flight sensor-fault detector, on made-up data where the answer is known (section 6.7, A9)."""
import numpy as np
import pytest

from turbine.flight_data import SENSORS
from turbine.sensor_faults import FROZEN_LIMIT, KINDS, Detector, inject, rule_findings

N = 4000
THRESHOLDS = {"level": 0.5, "spike": 3.0, "noise": 0.5, "explained": 0.05}


def flight(seed=0):
    """Every sensor follows the same smooth signal, so each can be estimated from the others."""
    t = np.arange(N)
    signal = np.sin(t / 300) + 0.3 * np.sin(t / 47 + seed)
    return np.c_[np.zeros((N, 4)), np.repeat(signal[:, None], 14, axis=1)].astype(np.float32)


def estimate(conditions, sensors, known):
    """Each sensor is estimated as the mean of the sensors the detector lets it see."""
    mean = (sensors * known).sum(axis=1) / np.maximum(known.sum(axis=1), 1)
    return np.repeat(mean[:, None], 14, axis=1)


@pytest.fixture
def detector():
    return Detector(estimate, np.zeros(18), np.ones(18), np.full(14, 0.01), THRESHOLDS)


def test_clean_flight_raises_nothing(detector):
    assert detector.detect(flight()) is None


@pytest.mark.parametrize("kind", ["bias", "drift", "spike", "noise"])
@pytest.mark.parametrize("sensor", [0, 7, 13])
def test_model_faults_name_the_sensor_after_they_start(detector, kind, sensor):
    x = inject(flight(), sensor, kind, 1500, 0.2, np.ones(14), np.random.default_rng(1))
    found = detector.detect(x)
    assert found["sensor"] in (SENSORS[sensor], "cannot tell"), found
    assert found["detected_at"] >= 1500 and found["method"] == "model"
    if found["sensor"] != "cannot tell":
        assert found["type"] == kind or {found["type"], kind} <= {"bias", "drift"}


def test_bias_and_drift_are_told_apart(detector):
    for kind in ("bias", "drift"):
        x = inject(flight(), 4, kind, 1500, 0.3, np.ones(14), np.random.default_rng(2))
        assert detector.detect(x)["type"] == kind


@pytest.mark.parametrize("kind", ["frozen", "missing"])
def test_rules_catch_frozen_and_missing_readings_first(detector, kind):
    x = inject(flight(), 5, kind, 2000, 0.0, np.ones(14), np.random.default_rng(0))
    found = detector.detect(x)
    assert (found["sensor"], found["type"], found["method"]) == (SENSORS[5], kind, "rule")
    assert found["detected_at"] == 2000


def test_a_short_repeat_is_not_frozen():
    x = flight()
    x[100:100 + FROZEN_LIMIT - 1, 6] = x[100, 6]
    assert rule_findings(x) == []
    x[100:100 + FROZEN_LIMIT, 6] = x[100, 6]
    assert rule_findings(x) == [(100, 2, "frozen")]


def test_a_change_no_single_sensor_explains_is_cannot_tell(detector):
    """Several sensors moving apart, as real wear might, must not be blamed on one sensor."""
    x = flight()
    x[1500:, 4:11] += 0.2
    assert detector.detect(x)["sensor"] == "cannot tell"


def test_missing_readings_never_poison_the_estimates(detector):
    x = inject(flight(), 0, "missing", 1000, 0.0, np.ones(14), np.random.default_rng(0))
    residual = detector.residuals(x)
    assert np.isnan(residual[1000:, 0]).all() and np.isfinite(residual[:, 1:]).all()


def test_every_fault_kind_changes_only_its_own_sensor():
    x = flight()
    for kind in KINDS:
        y = inject(x, 9, kind, 1000, 0.1, np.ones(14), np.random.default_rng(3))
        changed = np.nonzero(~np.isclose(np.nan_to_num(y, nan=1e9), x).all(axis=0))[0]
        assert list(changed) in ([4 + 9], []) and np.array_equal(y[:1000], x[:1000])


def test_warmup_stops_model_alarms_before_the_window_fills(detector):
    """Amendment 2, F8: a fault in the first seconds of a recording is not decided until the window is full."""
    x = inject(flight(), 3, "bias", 10, 0.3, np.ones(14), np.random.default_rng(3))
    assert detector.detect(x)["detected_at"] < 60
    found = detector.detect(x, warmup=60)
    assert found["detected_at"] >= 60 and found["sensor"] in (SENSORS[3], "cannot tell")


def test_warmup_keeps_the_missing_rule_from_the_first_row(detector):
    x = inject(flight(), 2, "missing", 0, 0.0, np.ones(14), np.random.default_rng(0))
    found = detector.detect(x, warmup=60)
    assert (found["type"], found["detected_at"]) == ("missing", 0)
