"""
Model bundles: everything needed to turn a reading into a decision, checked by hash.

models/v3/index.json names the active bundle and holds the hash of each bundle.json,
which in turn holds the hash of every other file. Nothing loads unless all of them match.
"""
import json
from pathlib import Path

from safetensors.torch import load_file

from . import freeze, policy
from .features import FeatureTransform
from .models import ANOMALY_PARAMS, NETWORKS, RUL_PARAMS, Autoencoder, DistanceDetector, TreeModel

BUNDLES = Path(__file__).resolve().parents[2] / "models" / "v3"
REQUIRED = {"bundle_id", "git_commit", "split_manifest_sha256", "features", "regimes", "models", "calibration",
            "limits", "policy", "policy_version", "evaluation_report_sha256", "saved_decisions_sha256"}


class BundleError(RuntimeError):
    pass


def _write(path, value):
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def read_index(root=None):
    try:
        return json.loads(((root or BUNDLES) / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BundleError("no readable bundle index") from e


def register(bundle_id, root=None):
    """Make a complete bundle on disk the active one, keeping the previous for rollback."""
    root = root or BUNDLES
    index = read_index(root) if (root / "index.json").exists() else {"active": None, "previous": None, "bundles": {}}
    index["bundles"][bundle_id] = freeze.file_sha256(root / bundle_id / "bundle.json")
    if index["active"] != bundle_id:
        index["previous"], index["active"] = index["active"], bundle_id
    _write(root / "index.json", index)


def rollback(root=None):
    """Return to the whole previous bundle."""
    root = root or BUNDLES
    index = read_index(root)
    if not index["previous"]:
        raise BundleError("no previous bundle")
    index["active"], index["previous"] = index["previous"], index["active"]
    _write(root / "index.json", index)


def load_net(net, path):
    net.load_state_dict(load_file(path))
    return net.eval()


def load_rul_model(kind, path, params=None):
    if kind == "trees":
        return TreeModel({k: v.numpy() for k, v in load_file(path).items()})
    if kind in NETWORKS:
        return load_net(NETWORKS[kind](**(params or RUL_PARAMS)), path)
    raise BundleError(f"unknown RUL model kind: {kind}")


def load_anomaly_model(kind, path):
    if kind == "distance":
        return DistanceDetector({k: v.numpy() for k, v in load_file(path).items()})
    if kind == "autoencoder":
        return load_net(Autoencoder(**ANOMALY_PARAMS), path)
    raise BundleError(f"unknown anomaly model kind: {kind}")


class Bundle:
    """The active bundle, or the named one. Raises BundleError if anything is off."""

    def __init__(self, bundle_id=None, root=None):
        root = root or BUNDLES
        index = read_index(root)
        self.id = bundle_id or index["active"]
        folder = root / str(self.id)
        manifest_file = folder / "bundle.json"
        if self.id not in index["bundles"] or not manifest_file.exists():
            raise BundleError(f"unknown bundle: {self.id}")
        if freeze.file_sha256(manifest_file) != index["bundles"][self.id]:
            raise BundleError("bundle.json does not match its recorded hash")

        m = self.manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if REQUIRED - set(m) or m["bundle_id"] != self.id:
            raise BundleError(f"incomplete bundle: missing {sorted(REQUIRED - set(m))}")
        hashes = {e["file"]: e["sha256"] for e in m["models"]}
        hashes["evaluation.json"] = m["evaluation_report_sha256"]
        hashes["saved_decisions.json"] = m["saved_decisions_sha256"]
        for name, expected in hashes.items():
            if not (folder / name).exists() or freeze.file_sha256(folder / name) != expected:
                raise BundleError(f"{name} is missing or changed")
        self.thresholds = m["calibration"]["anomaly_thresholds"]
        if set(self.thresholds) != set(m["regimes"]) or not all(self.thresholds.values()):
            raise BundleError("every regime needs an anomaly threshold")
        if m["policy_version"] != policy.POLICY_VERSION:
            raise BundleError("this code runs a different policy version")
        policy.check_settings(m["policy"])

        self.policy, self.limits = m["policy"], m["limits"]
        self.interval = m["calibration"]["interval"]
        self.transform = FeatureTransform(m["regimes"])
        self.rul_models = [load_rul_model(e["kind"], folder / e["file"], e.get("params"))
                           for e in m["models"] if e["role"] == "rul"]
        anomaly = [e for e in m["models"] if e["role"] == "anomaly"]
        if not self.rul_models or len(anomaly) != 1:
            raise BundleError("a bundle needs RUL weights and one anomaly model")
        self.anomaly_net = load_anomaly_model(anomaly[0].get("kind", "autoencoder"), folder / anomaly[0]["file"])
        self.folder = folder
