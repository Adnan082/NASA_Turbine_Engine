"""
Assign the 709 C-MAPSS training engines to their v3 splits (docs/V3_SPEC.md, 6.1).

The holdout and demonstration lists are copied from the specification and must not
be redrawn. The other 604 engines are assigned at random within each sub-dataset.
Validation is also halved here: "select" is for early stopping and model selection,
"policy" for policy and prompt tuning.

Usage: python training/make_split.py      Writes training/v3_split.json.
"""
import json
from pathlib import Path

import numpy as np

SEED = 20261219
ENGINES = {"FD001": 100, "FD002": 260, "FD003": 100, "FD004": 249}
SIZES = {  # fit, validation, calibration
    "FD001": (55, 13, 13), "FD002": (152, 37, 37), "FD003": (55, 13, 13), "FD004": (145, 35, 36),
}
HOLDOUT = {
    "FD001": [1, 11, 19, 23, 31, 32, 34, 45, 54, 71, 74, 77, 78, 84, 91],
    "FD002": [4, 26, 34, 40, 47, 65, 77, 85, 88, 110, 114, 127, 146, 148, 157, 178, 180, 183, 184, 200, 203,
              209, 224, 230, 251, 255],
    "FD003": [3, 10, 11, 18, 27, 41, 55, 59, 61, 69, 82, 86, 87, 91, 94],
    "FD004": [11, 15, 26, 41, 47, 55, 72, 79, 82, 92, 98, 104, 106, 118, 119, 122, 133, 134, 153, 167, 170,
              182, 216, 239, 243],
}
DEMONSTRATION = {
    "FD001": [5, 13, 40, 46], "FD002": [6, 43, 56, 74, 107, 125, 136, 223],
    "FD003": [29, 34, 56, 83], "FD004": [77, 97, 121, 148, 149, 175, 245, 249],
}
OUTPUT = Path(__file__).resolve().parent / "v3_split.json"


def make_split():
    rng = np.random.RandomState(SEED)
    fleets = {}
    for n, (fleet, total) in enumerate(ENGINES.items()):
        reserved = set(HOLDOUT[fleet]) | set(DEMONSTRATION[fleet])
        free = rng.permutation([u for u in range(1, total + 1) if u not in reserved]).tolist()
        fit, val, cal = SIZES[fleet]
        assert len(free) == fit + val + cal
        # odd engine alternates between the halves, so both hold 49
        half = (val + (n % 2 == 0)) // 2
        fleets[fleet] = {
            "fit": sorted(free[:fit]),
            "validation_select": sorted(free[fit:fit + half]),
            "validation_policy": sorted(free[fit + half:fit + val]),
            "calibration": sorted(free[fit + val:]),
            "holdout": HOLDOUT[fleet],
            "demonstration": DEMONSTRATION[fleet],
        }
    return {"seed": SEED, "fleets": fleets}


if __name__ == "__main__":
    split = make_split()
    OUTPUT.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8", newline="\n")
    names = list(split["fleets"]["FD001"])
    for fleet, parts in split["fleets"].items():
        print(fleet, {k: len(parts[k]) for k in names})
    print("Total", {k: sum(len(p[k]) for p in split["fleets"].values()) for k in names})
