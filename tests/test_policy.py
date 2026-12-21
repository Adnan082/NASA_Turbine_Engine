"""Interim policy 1.1.0: the table in section 7.2 and the properties in section 7.4."""
import itertools

import numpy as np
import pytest

from agent4_decision import (
    PRIORITIES, RULES, UNUSABLE_INPUT_RULE, DecisionAgent, count_priorities, template_report, urgent_records,
)

policy = DecisionAgent()
SEVERITIES = ["NORMAL", "SUSPICIOUS", "CRITICAL"]
RULS = [i / 10 for i in range(0, 1251)]
BAD_RULS = [None, float("nan"), float("inf"), -float("inf"), -0.1, 125.1, "5", True, np.float32("nan")]
BAD_SEVERITIES = [None, "", "UNKNOWN", "normal"]
# UNKNOWN is not a rank on this scale: it means there was no usable evidence.
URGENCY = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

TABLE = {  # upper RUL limit: priorities for NORMAL, SUSPICIOUS, CRITICAL
    10: ("HIGH", "HIGH", "CRITICAL"),
    20: ("HIGH", "HIGH", "HIGH"),
    50: ("LOW", "LOW", "MEDIUM"),
    100: ("NONE", "LOW", "LOW"),
    125: ("NONE", "LOW", "LOW"),
}


def urgency(rul, severity):
    return URGENCY[policy.decide(rul, severity)["priority"]]


def test_table_matches_the_specification_at_every_tenth_of_a_cycle():
    for rul in RULS:
        row = TABLE[next(limit for limit in TABLE if rul <= limit)]
        assert tuple(policy.decide(rul, s)["priority"] for s in SEVERITIES) == row, rul


def test_no_gap_between_bands():
    assert policy.decide(10.05, "NORMAL")["rule_id"] == "RUL_10_20_NORMAL"
    assert policy.decide(20.0001, "NORMAL")["rule_id"] == "RUL_20_50_NORMAL"


@pytest.mark.parametrize("severity", SEVERITIES)
def test_property_1_lower_rul_never_lowers_priority(severity):
    levels = [urgency(rul, severity) for rul in RULS]
    assert levels == sorted(levels, reverse=True)


def test_property_2_worse_anomaly_never_lowers_priority():
    for rul in RULS:
        levels = [urgency(rul, s) for s in SEVERITIES]
        assert levels == sorted(levels), rul


def test_property_3_rul_of_20_or_less_is_at_least_high():
    for rul, severity in itertools.product([r for r in RULS if r <= 20], SEVERITIES):
        assert urgency(rul, severity) >= URGENCY["HIGH"]


def test_property_4_every_combination_names_a_rule():
    named = {r[0] for r in RULES} | {UNUSABLE_INPUT_RULE}
    assert len(named) == len(RULES) + 1
    qualities = ["OK", "SUSPECT", "INVALID", "STALE", None, "other"]
    for rul, severity, quality in itertools.product(RULS[::5] + BAD_RULS, SEVERITIES + BAD_SEVERITIES, qualities):
        d = policy.decide(rul, severity, quality)
        assert d["rule_id"] in named
        assert d["priority"] in PRIORITIES
        assert d["policy_version"] == "1.1.0"


@pytest.mark.parametrize("quality", ["INVALID", "STALE", None, "other"])
def test_property_5_unusable_input_is_never_healthy(quality):
    for rul, severity in itertools.product(RULS[::5] + BAD_RULS, SEVERITIES + BAD_SEVERITIES):
        d = policy.decide(rul, severity, quality)
        assert d["priority"] == "UNKNOWN"
        assert d["decision"] != "HEALTHY"
        assert d["review_status"] == "NEEDS_REVIEW"


@pytest.mark.parametrize("rul", BAD_RULS)
def test_bad_rul_gives_unknown(rul):
    d = policy.decide(rul, "NORMAL")
    assert (d["priority"], d["data_quality"], d["reasons"]) == ("UNKNOWN", "INVALID", ["INVALID_RUL"])


@pytest.mark.parametrize("severity", BAD_SEVERITIES)
def test_bad_anomaly_status_gives_unknown(severity):
    d = policy.decide(100, severity)
    assert (d["priority"], d["reasons"]) == ("UNKNOWN", ["UNKNOWN_ANOMALY_STATUS"])


def test_models_disagree_only_for_normal_at_20_or_less():
    for rul, severity in itertools.product(RULS, SEVERITIES):
        d = policy.decide(rul, severity)
        expected = severity == "NORMAL" and rul <= 20
        assert ("MODELS_DISAGREE" in d["reasons"]) == expected
        assert (d["review_status"] == "NEEDS_REVIEW") == expected


def test_high_keeps_v1_inspection_times():
    for severity in ("NORMAL", "SUSPICIOUS"):
        assert "24 hours" in policy.decide(10, severity)["action"]
        assert "48 hours" in policy.decide(20, severity)["action"]


def test_helpers_handle_unknown():
    records = [
        {"engine_id": 1, "priority": "HIGH", "predicted_RUL": 3.0},
        {"engine_id": 2, "priority": "UNKNOWN", "predicted_RUL": None},
        {"engine_id": 3, "priority": "CRITICAL", "predicted_RUL": 9.0},
        {"engine_id": 4, "priority": "NONE", "predicted_RUL": 120.0},
        {"engine_id": 5, "priority": "CRITICAL", "predicted_RUL": 2.0},
    ]
    assert count_priorities(records) == {"CRITICAL": 2, "UNKNOWN": 1, "HIGH": 1, "MEDIUM": 0, "LOW": 0, "NONE": 1}
    assert [r["engine_id"] for r in urgent_records(records)] == [5, 3, 2, 1]


def test_template_report_for_unknown_does_not_say_healthy():
    text = template_report(7, {"predicted_RUL": None, **policy.decide(None, "UNKNOWN", "INVALID", ["MISSING_SENSOR"])})
    assert "HEALTHY" not in text and "MISSING_SENSOR" in text and "not available" in text
