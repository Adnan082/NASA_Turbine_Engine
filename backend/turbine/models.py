"""Network definitions. Weights are stored as safetensors, never as pickles."""
import numpy as np
import torch
from torch import nn

MAX_RUL = 125.0
# v1's Optuna result, found by a search over all 709 training engines. Inherited, not re-tuned.
RUL_PARAMS = dict(filters=64, kernel=3, hidden=128, layers=2, dropout=0.15199452886924075)
RUL_LR = 0.000830315325478894
ANOMALY_PARAMS = dict(hidden=64)
ANOMALY_LR = 0.009621810900958797


class RULNet(nn.Module):
    def __init__(self, sensors=16, filters=64, kernel=3, hidden=128, layers=2, dropout=0.15):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(sensors, filters, kernel, padding=kernel // 2), nn.ReLU(), nn.BatchNorm1d(filters),
            nn.Conv1d(filters, filters, kernel, padding=kernel // 2), nn.ReLU(), nn.BatchNorm1d(filters))
        self.bilstm = nn.LSTM(filters, hidden, layers, dropout=dropout, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(hidden * 2, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        x = self.cnn(x.permute(0, 2, 1)).permute(0, 2, 1)
        x, _ = self.bilstm(x)
        return self.fc(x[:, -1]).squeeze(1)


class Autoencoder(nn.Module):
    def __init__(self, sensors=16, hidden=64):
        super().__init__()
        self.encoder = nn.LSTM(sensors, hidden, batch_first=True)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.output_layer = nn.Linear(hidden, sensors)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        decoded, _ = self.decoder(hidden[-1].unsqueeze(1).repeat(1, x.size(1), 1))
        return self.output_layer(decoded)


@torch.no_grad()
def _run(function, windows, index, batch):
    parts = [function(torch.from_numpy(windows.get(index[i:i + batch]))).numpy()
             for i in range(0, len(index), batch)]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)


def window_summary(windows, index):
    """Last value, recent and full means, slope and spread of each sensor in the window."""
    steps = windows.get(index[:1]).shape[1] if len(index) else 1
    t = np.arange(steps, dtype=np.float32) - (steps - 1) / 2
    parts = []
    for i in range(0, len(index), 4096):
        x = windows.get(index[i:i + 4096])
        parts.append(np.concatenate([
            x[:, -1], x[:, -5:].mean(1), x[:, -15:].mean(1), x.mean(1),
            np.einsum("ntf,t->nf", x, t) / (t ** 2).sum(), x.std(1)], axis=1))
    return np.concatenate(parts)


class TreeModel:
    """Gradient-boosted trees held as plain arrays, so no pickle is ever loaded."""

    FIELDS = {"feature": np.int64, "threshold": np.float64, "left": np.int64, "right": np.int64,
              "value": np.float64, "roots": np.int64, "baseline": np.float64}

    def __init__(self, arrays):
        self.arrays = {k: np.asarray(arrays[k], dtype=t) for k, t in self.FIELDS.items()}

    @classmethod
    def from_sklearn(cls, model):
        """Copy a fitted HistGradientBoostingRegressor. A leaf points to itself."""
        parts, roots, offset = {k: [] for k in ("feature", "threshold", "left", "right", "value")}, [], 0
        for (tree,) in model._predictors:
            nodes, own = tree.nodes, np.arange(len(tree.nodes))
            leaf = nodes["is_leaf"].astype(bool)
            parts["feature"].append(np.where(leaf, 0, nodes["feature_idx"]))
            parts["threshold"].append(np.where(leaf, 0.0, nodes["num_threshold"]))
            parts["left"].append(np.where(leaf, own, nodes["left"]) + offset)
            parts["right"].append(np.where(leaf, own, nodes["right"]) + offset)
            parts["value"].append(nodes["value"])
            roots.append(offset)
            offset += len(nodes)
        return cls({k: np.concatenate(v) for k, v in parts.items()} | {
            "roots": roots, "baseline": np.ravel(model._baseline_prediction)})

    def predict(self, features):
        a, out = self.arrays, []
        for i in range(0, len(features), 2048):
            x = np.asarray(features[i:i + 2048], dtype=np.float64)
            rows = np.arange(len(x))[:, None]
            node = np.tile(a["roots"], (len(x), 1))
            while True:
                go_left = x[rows, a["feature"][node]] <= a["threshold"][node]
                after = np.where(go_left, a["left"][node], a["right"][node])
                if (after == node).all():
                    break
                node = after
            out.append(a["value"][node].sum(axis=1) + a["baseline"][0])
        return np.concatenate(out)


def predict_rul(models, windows, index, batch=512):
    """Mean of the models' predictions, each clipped to the range the target allows."""
    trees = [m for m in models if isinstance(m, TreeModel)]
    features = window_summary(windows, index) if trees else None
    predictions = []
    for m in models:
        if isinstance(m, TreeModel):
            raw = m.predict(features)
        else:
            m.eval()
            raw = _run(m, windows, index, batch)
        predictions.append(np.clip(raw, 0, MAX_RUL))
    return np.mean(predictions, axis=0)


def reconstruction_error(net, windows, index, batch=512):
    net.eval()
    return _run(lambda x: ((net(x) - x) ** 2).mean(dim=(1, 2)), windows, index, batch)
