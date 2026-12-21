"""Record the freeze that unlocks the holdout. Usage: python training/freeze_v3.py YYYY-MM-DD"""
import json
import sys

from common import ROOT  # noqa: F401  (sets up the import path)
from turbine import freeze

PLAN = ("Open the holdout and the 707 test engines once with training/evaluate_holdout.py. If the shipped "
        "policy misses more engines than the RUL-only rule on the holdout, the RUL-only rule ships instead.")

if __name__ == "__main__":
    print(json.dumps(freeze.write(sys.argv[1], "v3.0 models, thresholds and policy are final", PLAN), indent=1))
