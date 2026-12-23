"""Policy 2.0.0: the properties in section 7.4, for every setting the tuning may choose."""
import itertools
import random

import pytest

from turbine.policy import RUL_ONLY, RULE_IDS, URGENCY, EnginePolicy, check_settings

SETTINGS = [RUL_ONLY] + [
    {"kind": "v3", "urgent_rul": u, "rul_persistence": r, "anomaly_persistence": a, "hold_margin": h}
    for u, r, a, h in itertools.product([10, 16, 24], [[1, 1], [2, 3], [3, 5]], [[1, 1], [3, 5]], [0, 10])]
SEVERITIES = ["NORMAL", "SUSPICIOUS", "CRITICAL"]
QUALITIES = ["OK", "SUSPECT", "INVALID", "STALE", None, "other"]
BAD_RULS = [None, float("nan"), float("inf"), -1, 126, "5", True]


def run(settings, history):
    policy = EnginePolicy(settings)
    return [policy.decide(*step) for step in history]


def random_history(rng, length=12):
    return [(rng.uniform(0, 125) if rng.random() < 0.5 else rng.uniform(0, 30), rng.choice(SEVERITIES))
            for _ in range(length)]


@pytest.mark.parametrize("settings", SETTINGS)
def test_1_and_2_worse_evidence_never_lowers_priority(settings):
    rng = random.Random(1)
    for _ in range(60):
        history = random_history(rng)
        lower_rul = [(max(0, r - rng.choice([0, 0, 5, 40])), s) for r, s in history]
        worse = [(r, rng.choice(SEVERITIES[SEVERITIES.index(s):])) for r, s in history]
        base = [URGENCY[d["priority"]] for d in run(settings, history)]
        for changed in (lower_rul, worse):
            assert all(URGENCY[d["priority"]] >= b for d, b in zip(run(settings, changed), base))


@pytest.mark.parametrize("settings", SETTINGS)
def test_3_confirmed_low_rul_is_at_least_high(settings):
    assert settings["urgent_rul"] >= 10
    k = settings["rul_persistence"][0]
    for severity in SEVERITIES:
        decisions = run(settings, [(100, "NORMAL")] * 6 + [(settings["urgent_rul"], severity)] * k)
        assert URGENCY[decisions[-1]["priority"]] >= URGENCY["HIGH"]


@pytest.mark.parametrize("settings", SETTINGS)
def test_4_every_combination_names_a_rule(settings):
    for rul, severity, quality in itertools.product([0, 10, 10.5, 20, 50, 50.1, 125] + BAD_RULS,
                                                    SEVERITIES + [None, "x"], QUALITIES):
        assert run(settings, [(rul, severity, quality)])[0]["rule_id"] in RULE_IDS


@pytest.mark.parametrize("settings", SETTINGS)
def test_5_unusable_input_never_reads_as_healthy(settings):
    bad = [(5, "NORMAL", q) for q in ("INVALID", "STALE", None, "other")] + [(r, "NORMAL") for r in BAD_RULS]
    for step in bad:
        for before in ([], [(120, "NORMAL")] * 6, [(30, "NORMAL")] * 6, [(5, "CRITICAL")] * 6):
            decision = run(settings, before + [step])[-1]
            assert decision["priority"] != "NONE"
            assert decision["review_status"] == "NEEDS_REVIEW"


def test_a1_critical_stays_critical_when_a_sensor_drops_out():
    settings = SETTINGS[-1]
    decisions = run(settings, [(5, "CRITICAL")] * 6 + [(None, "UNKNOWN", "INVALID", ["MISSING_SENSOR"])] * 3)
    assert [d["priority"] for d in decisions[-4:]] == ["CRITICAL"] * 4
    assert decisions[-1]["rule_id"] == "KEPT_LAST_VALID"


def test_healthy_engine_with_missing_data_becomes_unknown():
    decision = run(SETTINGS[-1], [(120, "NORMAL")] * 6 + [(None, "UNKNOWN", "INVALID")])[-1]
    assert (decision["priority"], decision["rule_id"]) == ("UNKNOWN", "UNUSABLE_INPUT")


@pytest.mark.parametrize("change", [{"urgent_rul": 9}, {"rul_persistence": [3, 2]}, {"hold_margin": -1},
                                    {"kind": "llm"}])
def test_unsafe_settings_are_refused(change):
    with pytest.raises(ValueError):
        check_settings({**RUL_ONLY, **change})
