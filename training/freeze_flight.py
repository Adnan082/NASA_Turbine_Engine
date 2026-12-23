"""Record the freeze that unlocks the N-CMAPSS test engines. Usage: python training/freeze_flight.py YYYY-MM-DD"""
import json
import subprocess
import sys

from common import ROOT
from turbine import flight_data
from turbine.freeze import file_sha256

FILES = ["backend/turbine/flight_data.py", "backend/turbine/flight_model.py", "backend/turbine/sensor_faults.py",
         "training/evaluate_flight.py"] + sorted(
    str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "models" / "v3" / "flight-v3.1.0").iterdir())

if __name__ == "__main__":
    if flight_data.FREEZE_FILE.exists():
        raise SystemExit("already frozen")
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                      text=True, check=True).stdout.strip():
        raise SystemExit("commit every change before freezing")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    record = {"date": sys.argv[1], "commit": commit, "reason": "v3.1 sensor-fault detector is final",
              "plan": "Score test engines 11, 14 and 15 once with training/evaluate_flight.py --test. "
                      "Three engines: report case studies, not rates.",
              "files": {f: file_sha256(ROOT / f) for f in FILES}}
    flight_data.FREEZE_FILE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=2))
