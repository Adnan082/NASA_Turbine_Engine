"""Where results live, and the rebuilt dashboard file (section 15.2)."""
import json

import pytest

import results_store
from agent4_decision import count_priorities
from rebuild_results_v1_1 import rebuild
from results_store import V1_SNAPSHOT, load_results, write_results


@pytest.fixture(scope="module")
def snapshot():
    return json.loads(V1_SNAPSHOT.read_text(encoding="utf-8"))


def test_v1_snapshot_is_refused_for_reading_and_writing():
    with pytest.raises(ValueError):
        write_results({}, V1_SNAPSHOT)
    with pytest.raises(ValueError):
        load_results(V1_SNAPSHOT)


def test_missing_or_broken_file_never_falls_back(tmp_path):
    assert load_results(tmp_path / "none.json")["results"] == {}
    (tmp_path / "broken.json").write_text("{")
    assert load_results(tmp_path / "broken.json")["results"] == {}


def test_write_is_atomic(tmp_path):
    path = tmp_path / "r.json"
    write_results({"results": {"1": {}}}, path)
    with pytest.raises(ValueError):
        write_results({"results": {"1": {"predicted_RUL": float("nan")}}}, path)
    assert load_results(path) == {"results": {"1": {}}}
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_rebuilt_counts_match_the_specification(snapshot):
    records = rebuild(snapshot)["results"].values()
    before = count_priorities(snapshot["results"].values())
    after = count_priorities(records)
    order = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE", "UNKNOWN"]
    assert [before[p] for p in order] == [10, 19, 33, 128, 517, 0]
    assert [after[p] for p in order] == [10, 93, 15, 219, 370, 0]
    assert sum("MODELS_DISAGREE" in r["reasons"] for r in records) == 56


def test_committed_file_is_what_the_script_produces(snapshot):
    path = results_store.DASHBOARD_DIR / "results_v1_1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if "source" not in data:
        pytest.skip("results_v1_1.json was written by a pipeline run, not the rebuild script")
    assert data == rebuild(snapshot)
