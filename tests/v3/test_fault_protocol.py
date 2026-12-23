"""Noise, synthetic faults and the false-alarm budget of the paper protocol (Amendment 2, Step B)."""
import numpy as np
import pytest

from turbine import fault_protocol as fp
from turbine.flight_data import SENSORS

MAX_POWER = np.array([600, 1600, 1400, 1100, 20, 15, 20, 25, 400, 400, 15, 2300, 9000, 4.0])
RMS = MAX_POWER * 0.8


def flight(n=3000):
    t = np.arange(n)
    sensors = MAX_POWER * (0.8 + 0.1 * np.sin(t / 300))[:, None]
    return np.c_[np.ones((n, 4)), sensors].astype(np.float32)


def test_noise_sigma_follows_kobayashi_and_simon_by_sensor_class():
    sigma = fp.unit_sigma(MAX_POWER)
    assert sigma[SENSORS.index("T48")] == pytest.approx(0.0075 * 1400)
    assert sigma[SENSORS.index("Ps30")] == pytest.approx(0.005 * 400)
    assert sigma[SENSORS.index("Nc")] == pytest.approx(0.0025 * 9000)
    assert sigma[SENSORS.index("Wf")] == pytest.approx(0.01 * 4.0)
    assert set(fp.SENSOR_CLASS) == set(SENSORS)


def test_noise_levels():
    assert not fp.noise_sigma("none", MAX_POWER, RMS).any()
    assert fp.noise_sigma("65dB", MAX_POWER, RMS) == pytest.approx(10 ** (-65 / 20) * RMS)
    assert fp.noise_sigma(2.0, MAX_POWER, RMS) == pytest.approx(2 * fp.unit_sigma(MAX_POWER))
    with pytest.raises(ValueError):
        fp.noise_sigma(3.0, MAX_POWER, RMS)


def test_noise_is_fixed_sigma_on_sensors_only():
    x = np.c_[np.ones((200_000, 4)), np.tile(MAX_POWER * 0.5, (200_000, 1))].astype(np.float32)
    sigma = fp.unit_sigma(MAX_POWER)
    noisy = fp.add_noise(x, sigma, np.random.default_rng(0))
    assert (noisy[:, :4] == 1).all()
    assert noisy[:, 4:].std(axis=0) == pytest.approx(sigma, rel=0.02)


@pytest.mark.parametrize("unit, size", [("noise_sigma", 2), ("percent", 3)])
def test_sizes_are_absolute_and_described_three_ways(unit, size):
    i = SENSORS.index("T30")
    amount = fp.magnitude(size, unit, i, MAX_POWER)
    described = fp.describe(amount, i, MAX_POWER, np.full(14, 10.0))
    assert described[unit if unit == "noise_sigma" else "percent_of_max_power"] == pytest.approx(size)
    assert described["spread_sd"] == pytest.approx(amount / 10, abs=1e-4)


@pytest.mark.parametrize("kind", fp.KINDS)
def test_each_fault_changes_only_its_sensor_from_its_start(kind):
    x = flight()
    y = fp.inject(x, 6, kind, 1000, 5.0, np.random.default_rng(1))
    changed = ~np.isclose(np.nan_to_num(y, nan=-1e9), x)
    assert not changed[:1000].any()
    assert not changed[:, np.arange(18) != 4 + 6].any()
    if kind != "stuck":
        assert changed[1000:, 4 + 6].any()


def test_fault_shapes():
    x, i, rng = flight(), 4 + 6, np.random.default_rng(2)
    assert np.allclose(fp.inject(x, 6, "bias", 1000, 5.0, rng)[1000:, i] - x[1000:, i], 5.0, atol=1e-3)
    drift = fp.inject(x, 6, "drift", 1000, 5.0, rng)[:, i] - x[:, i]
    assert drift[1000 + fp.DRIFT_SECONDS] == pytest.approx(5.0, abs=1e-3)
    spikes = fp.inject(x, 6, "spike", 1000, 5.0, rng)[:, i] - x[:, i]
    assert (np.abs(spikes) > 4.9).sum() == fp.SPIKES and np.flatnonzero(np.abs(spikes) > 1).max() < 1000 + 600
    assert (fp.inject(x, 6, "stuck", 1000, 0, rng)[1000:, i] == x[1000, i]).all()
    assert np.isnan(fp.inject(x, 6, "missing", 1000, 0, rng)[1000:, i]).all()


def test_threshold_keeps_false_alarms_within_the_budget():
    rng = np.random.default_rng(3)
    flight_max, seconds = rng.random(400), np.full(400, 5400)  # 600 flight hours
    for budget in (0.001, 0.01, 0.05):
        threshold = fp.threshold_for_budget(flight_max, seconds, budget)
        alarms = flight_max > threshold
        assert fp.alarms_per_flight_hour(alarms, seconds) <= budget
        assert alarms.sum() == int(budget * 600)


def test_reference_comes_from_development_files_only(tmp_path):
    import json
    files = {f: {"sensors": {s: {"p99_5": 100.0 + k, "rms": 50.0} for s in SENSORS}} for k, f in enumerate(fp.DEVELOPMENT_FILES)}
    files["N-CMAPSS_DS04"] = {"sensors": {s: {"p99_5": 1e9, "rms": 1e9} for s in SENSORS}}
    path = tmp_path / "audit.json"
    path.write_text(json.dumps({"files": files}))
    ref = fp.reference(path)
    assert ref["max_power"] == pytest.approx(np.full(14, 102.0)) and ref["rms"] == pytest.approx(np.full(14, 50.0))
    assert not {"N-CMAPSS_DS04", "N-CMAPSS_DS07"} & set(fp.DEVELOPMENT_FILES)
