"""The freeze record that unlocks the holdout and test engines (docs/V3_SPEC.md, 6.2)."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE_FILE = ROOT / "reports" / "v3" / "freeze.json"
INDEX_FILE = ROOT / "models" / "v3" / "index.json"


class FreezeError(RuntimeError):
    pass


def file_sha256(path):
    content = Path(path).read_bytes()
    if Path(path).suffix in (".json", ".py"):  # Windows checkouts store text with CRLF
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def code_sha256():
    """One hash over the code that turns readings into decisions."""
    files = ["features.py", "models.py", "policy.py", "scoring.py", "bundle.py"]
    joined = "".join(file_sha256(Path(__file__).parent / f) for f in files)
    return hashlib.sha256(joined.encode()).hexdigest()


def running_version():
    from . import policy

    try:
        index = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    except OSError as e:
        raise FreezeError("no active model bundle") from e
    return {
        "bundle_id": index["active"],
        "bundle_sha256": index["bundles"][index["active"]],
        "policy_version": policy.POLICY_VERSION,
        "code_sha256": code_sha256(),
    }


def verify():
    """Raise unless a freeze record exists and matches the running version."""
    if not FREEZE_FILE.exists():
        raise FreezeError(f"{FREEZE_FILE.name} does not exist")
    record = json.loads(FREEZE_FILE.read_text(encoding="utf-8"))
    for key, value in running_version().items():
        if record.get(key) != value:
            raise FreezeError(f"{key} changed after the freeze, so the holdout is spent")
    return record


def write(date, reason, plan):
    if FREEZE_FILE.exists():
        raise FreezeError("already frozen")
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if dirty.strip():
        raise FreezeError("commit every change before freezing")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    record = {"date": date, "reason": reason, "commit": commit, **running_version(), "plan": plan}
    FREEZE_FILE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return record
