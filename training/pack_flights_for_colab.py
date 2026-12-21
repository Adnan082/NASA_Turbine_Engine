"""
Pack flight_pack.zip for training/colab_flight.ipynb, beside the DS02 file and outside the repository.

Holds the fit and validation engines of N-CMAPSS DS02. The three test engines are not included.
Set NCMAPSS_FILE to the .h5 file first. Usage: python training/pack_flights_for_colab.py
"""
import zipfile

import numpy as np

from common import ROOT
from turbine import flight_data
from turbine.freeze import file_sha256


def main():
    if file_sha256(flight_data.source_file()) != flight_data.FILE_SHA256:
        raise SystemExit("This is not the published DS02 file")
    arrays = {f"{split}_{key}": value for split in ("fit", "validation") for key, value in (
        ("readings", flight_data.load_readings(split)), ("unit", flight_data.load_labels(split)["unit"].astype("int8")))}
    folder = flight_data.source_file().parent
    np.savez(folder / "flight_data.npz", **arrays)
    target = folder / "flight_pack.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(folder / "flight_data.npz", "flight_data.npz")
        z.write(ROOT / "backend" / "turbine" / "flight_model.py", "flight_model.py")
        z.write(ROOT / "training" / "train_flight_gpu.py", "train_flight_gpu.py")
    (folder / "flight_data.npz").unlink()
    print({k: v.shape for k, v in arrays.items()})
    print(f"{target} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
