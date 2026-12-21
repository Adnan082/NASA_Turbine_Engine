"""
Does engine wear change during a flight, and how often do healthy sensors repeat a value?
Reads the four fit engines only. Writes reports/v3/flight_wear_check.json.
"""
import json

import numpy as np

from common import REPORTS
from turbine import flight_data


def longest_run(values, starts):
    same = np.r_[False, values[1:] == values[:-1]]
    same[starts[:-1]] = False
    index = np.arange(len(values))
    return int((index - np.maximum.accumulate(np.where(same, 0, index))).max()) + 1


def main():
    import h5py

    labels = flight_data.load_labels("fit")
    starts = flight_data.flight_starts(labels)
    with h5py.File(flight_data.source_file(), "r") as f:  # wear parameters are labels, read here only
        names = [n.decode() for n in np.ravel(f["T_var"][:])]
        wear = f["T_dev"][:][np.isin(f["A_dev"][:, 0].astype(int), flight_data.SPLITS["fit"])]
    low, high = (op.reduceat(wear, starts[:-1]) for op in (np.minimum, np.maximum))
    readings = flight_data.load_readings("fit")
    report = {
        "engines": list(flight_data.SPLITS["fit"]), "flights": len(starts) - 1,
        "wear": {n: {"largest_change_within_a_flight": float((high - low)[:, i].max()),
                     "range_over_all_flights": float(high[:, i].max() - low[:, i].min())} for i, n in enumerate(names)},
        "longest_run_of_one_value_seconds": {c: longest_run(readings[:, i], starts)
                                             for i, c in enumerate(flight_data.COLUMNS)},
    }
    report["conclusion"] = ("Wear is constant within every flight. The in-flight view must not claim to show wear "
                            "developing during a flight.") if not (high - low).any() else "Wear changes within flights."
    (REPORTS / "flight_wear_check.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
