"""
The one place that knows where current results live.

Results go to dashboard/results_v1_1.json (override with TURBINE_RESULTS_FILE).
dashboard/live_results.json is the frozen v1 snapshot: its decisions contain
defect D1, so it is never written to and never used as a fallback.
"""
import json
import os
import tempfile
import time
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"
V1_SNAPSHOT = DASHBOARD_DIR / "live_results.json"
RESULTS_FILE = Path(os.getenv("TURBINE_RESULTS_FILE") or DASHBOARD_DIR / "results_v1_1.json")

NO_RESULTS_MESSAGE = "No current results"


def _checked(path):
    path = Path(path or RESULTS_FILE)
    if path.resolve() == V1_SNAPSHOT.resolve():
        raise ValueError("live_results.json is the frozen v1 snapshot and cannot hold current results")
    return path


def load_results(path=None):
    """Current results, or an empty "waiting" payload if there are none."""
    path = _checked(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        return {"status": "waiting", "total": 0, "results": {}}
    return data


def write_results(data, path=None):
    """Write through a temporary file and a rename, so readers never see half a file."""
    path = _checked(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, allow_nan=False)
        os.chmod(tmp, 0o644)  # mkstemp makes the file private to this user
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                # Windows refuses the rename while a reader has the file open.
                if attempt == 19:
                    raise
                time.sleep(0.05)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
