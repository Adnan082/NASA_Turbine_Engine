"""
Decision policy 2.0.0 (docs/V3_SPEC.md, sections 7.1, 7.3 and 7.4).

RUL alone sets a minimum priority and anomaly evidence can only raise it. Both must
persist: the policy acts on the k-th lowest of the last n RUL predictions, and on the
k-th worst of the last n anomaly statuses. Settings come from the model bundle.
"""
import math
import numbers
from collections import deque

POLICY_VERSION = "2.0.0"
URGENCY = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
# Most urgent first. UNKNOWN is shown as "Needs review".
DISPLAY_ORDER = ["CRITICAL", "UNKNOWN", "HIGH", "MEDIUM", "LOW", "NONE"]
SEVERITY = ["NORMAL", "SUSPICIOUS", "CRITICAL"]
CRITICAL_RUL, WATCH_RUL, MAX_RUL = 10, 50, 125

RUL_ONLY = {"kind": "rul_only", "urgent_rul": 20, "rul_persistence": [1, 1],
            "anomaly_persistence": [1, 1], "hold_margin": 0}


def check_settings(s):
    """Refuse settings that could break the safety properties."""
    ok = (s["kind"] in ("v3", "rul_only") and CRITICAL_RUL <= s["urgent_rul"] <= WATCH_RUL
          and s["hold_margin"] >= 0
          and all(1 <= s[p][0] <= s[p][1] for p in ("rul_persistence", "anomaly_persistence")))
    if not ok:
        raise ValueError(f"unsafe policy settings: {s}")


def is_valid_rul(rul):
    return (isinstance(rul, numbers.Real) and not isinstance(rul, bool)
            and math.isfinite(rul) and 0 <= rul <= MAX_RUL)


def base_rule(rul, severity, settings):
    """(rule_id, priority) for confirmed evidence."""
    if settings["kind"] == "rul_only":
        return ("RUL_ONLY_URGENT", "HIGH") if rul <= settings["urgent_rul"] else ("RUL_ONLY_CLEAR", "NONE")
    if rul <= CRITICAL_RUL:
        return ("RUL_AND_ANOMALY_CRITICAL", "CRITICAL") if severity == "CRITICAL" else ("RUL_10", "HIGH")
    if rul <= settings["urgent_rul"]:
        return "RUL_URGENT", "HIGH"
    if rul <= WATCH_RUL:
        return ("WATCH_ANOMALY_CRITICAL", "MEDIUM") if severity == "CRITICAL" else ("WATCH", "LOW")
    return ("CLEAR", "NONE") if severity == "NORMAL" else ("ANOMALY_ONLY", "LOW")


RULE_IDS = {"RUL_ONLY_URGENT", "RUL_ONLY_CLEAR", "RUL_AND_ANOMALY_CRITICAL", "RUL_10", "RUL_URGENT",
            "WATCH_ANOMALY_CRITICAL", "WATCH", "CLEAR", "ANOMALY_ONLY", "HELD_URGENT",
            "KEPT_LAST_VALID", "UNUSABLE_INPUT"}


class EnginePolicy:
    """The policy's memory of one engine. Call `decide` once per cycle, in order."""

    def __init__(self, settings):
        check_settings(settings)
        self.settings = settings
        self._ruls = deque(maxlen=settings["rul_persistence"][1])
        self._severities = deque(maxlen=settings["anomaly_persistence"][1])
        self._last_valid = None

    def decide(self, rul, severity, data_quality="OK", reasons=()):
        reasons = list(reasons)
        if data_quality in ("OK", "SUSPECT"):
            if not is_valid_rul(rul):
                reasons.append("INVALID_RUL")
                data_quality = "INVALID"
            elif severity not in SEVERITY:
                reasons.append("UNKNOWN_ANOMALY_STATUS")
                data_quality = "INVALID"
        elif data_quality != "STALE":
            data_quality = "INVALID"

        if data_quality in ("INVALID", "STALE"):
            # Keep the last valid priority, but never let missing data read as healthy (R3).
            if self._last_valid in (None, "NONE"):
                rule_id, priority = "UNUSABLE_INPUT", "UNKNOWN"
            else:
                rule_id, priority = "KEPT_LAST_VALID", self._last_valid
            return self._result(rule_id, priority, data_quality, reasons)

        self._ruls.append(rul)
        self._severities.append(SEVERITY.index(severity))
        k_rul, k_anomaly = self.settings["rul_persistence"][0], self.settings["anomaly_persistence"][0]
        confirmed_rul = sorted(self._ruls)[min(k_rul, len(self._ruls)) - 1]
        confirmed = SEVERITY[sorted(self._severities, reverse=True)[min(k_anomaly, len(self._severities)) - 1]]

        rule_id, priority = base_rule(confirmed_rul, confirmed, self.settings)
        was_urgent = self._last_valid in ("HIGH", "CRITICAL")
        if (was_urgent and URGENCY[priority] < URGENCY["HIGH"]
                and confirmed_rul <= self.settings["urgent_rul"] + self.settings["hold_margin"]):
            rule_id, priority = "HELD_URGENT", "HIGH"
        self._last_valid = priority

        if self.settings["kind"] == "v3" and confirmed == "NORMAL" and confirmed_rul <= self.settings["urgent_rul"]:
            reasons.append("MODELS_DISAGREE")
        return self._result(rule_id, priority, data_quality, reasons)

    @staticmethod
    def _result(rule_id, priority, data_quality, reasons):
        needs_review = bool(reasons) or data_quality != "OK" or priority == "UNKNOWN"
        return {"priority": priority, "data_quality": data_quality,
                "review_status": "NEEDS_REVIEW" if needs_review else "NOT_NEEDED",
                "reasons": reasons, "rule_id": rule_id, "policy_version": POLICY_VERSION}
