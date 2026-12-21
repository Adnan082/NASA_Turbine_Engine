import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in ("", "agents", "pipeline", "event_bus", "scripts"):
    path = str(ROOT / folder)
    if path not in sys.path:
        sys.path.append(path)
