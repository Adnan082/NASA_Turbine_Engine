"""The v1 and v2 models and results must never change (docs/V3_SPEC.md, section 3.4)."""
import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

PROTECTED = {
    "dashboard/live_results.json": "0962c3e39b53bf9c39adaa55c83ad9317ab9e6ad",
    "models/agent1_autoencoder.pt": "cc1494deaf6f96d8fe3802e78b9e449ec4e4fb59",
    "models/agent2_rul_predictor.pt": "3eb1a13ea6f20065a3cd806ae25e0cf468523380",
    "models/v2/agent1_autoencoder.pt": "9cb07f39546fccef771ac61f2482e83ae7025989",
    "models/v2/agent2_rul_predictor.pt": "a1fa8e477f7a6cbc27e6394643f924416dde5436",
    "reports/v1/metrics.json": "d623a5ebc2c6e6574b3cb86fd31e1eee06d8bf96",
    "reports/v2/anomaly_metrics.json": "8aeaefebfa29a6bbbbfd7e16cc4fd81f252721b5",
    "reports/v2/metrics.json": "3eb577406620bec2480a938476f073a000438f5a",
}


def git_blob_id(path):
    content = path.read_bytes()
    if path.suffix == ".json":  # Windows checkouts store text with CRLF
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


@pytest.mark.parametrize("name, blob_id", PROTECTED.items())
def test_protected_file_is_unchanged(name, blob_id):
    assert git_blob_id(ROOT / name) == blob_id
