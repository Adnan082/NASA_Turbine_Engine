"""Interval maths, tree export, the parallel training step and the backtest measures."""
import numpy as np
import pandas as pd
import pytest
import torch

from fast_step import ParallelStep, parallel_reconstruction_step
from turbine import backtest
from turbine.intervals import calibrate, fit_scale, interval
from turbine.models import RUL_PARAMS, Autoencoder, RULNet, TreeModel


def test_parallel_step_gives_the_ordinary_gradient():
    threads = torch.get_num_threads()
    try:
        torch.manual_seed(0)
        x, y = torch.randn(64, 50, 16), torch.rand(64) * 125
        net = RULNet(**{**RUL_PARAMS, "dropout": 0.0})
        loss = ((net(x) - y) ** 2).mean()
        loss.backward()
        expected = [p.grad.clone() for p in net.parameters()]
        net.zero_grad()
        assert ParallelStep(net, 3).backward(x, y) == pytest.approx(loss.item(), rel=1e-5)
        for p, e in zip(net.parameters(), expected):
            assert torch.allclose(p.grad, e, rtol=1e-3, atol=1e-3 * float(e.abs().max()))
    finally:
        torch.set_num_threads(threads)


def test_parallel_autoencoder_step_gives_the_ordinary_gradient():
    from concurrent.futures import ThreadPoolExecutor
    torch.manual_seed(0)
    net, x = Autoencoder(), torch.randn(64, 50, 16)
    loss = ((net(x) - x) ** 2).mean()
    loss.backward()
    expected = [p.grad.clone() for p in net.parameters()]
    with ThreadPoolExecutor(3) as pool:
        assert parallel_reconstruction_step(net, x, pool, 3) == pytest.approx(loss.item(), rel=1e-5)
    for p, e in zip(net.parameters(), expected):
        assert torch.allclose(p.grad, e, atol=1e-3 * float(e.abs().max()))


def test_tree_export_matches_sklearn():
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.RandomState(0)
    X = rng.normal(size=(500, 6))
    y = X[:, 0] * 3 + (X[:, 1] > 0) * X[:, 2]
    model = HistGradientBoostingRegressor(max_iter=30).fit(X, y)
    assert np.allclose(TreeModel.from_sklearn(model).predict(X), model.predict(X), atol=1e-9)


@pytest.mark.parametrize("adaptive", [False, True])
def test_conformal_coverage_and_no_gaps(adaptive):
    rng = np.random.RandomState(0)

    def sample(n):
        actual = rng.uniform(0, 125, n)
        return np.clip(actual + rng.normal(0, 2 + actual / 10), 0, 125), actual

    scale = fit_scale(*sample(4000)) if adaptive else None
    hits = []
    for _ in range(200):
        low_high = calibrate(*sample(99), scale=scale)
        predicted, actual = sample(200)
        low, high = interval(predicted, low_high)
        hits.append(np.mean((actual >= low) & (actual <= high)))
    assert 0.885 < np.mean(hits) < 0.93
    low, high = interval(np.array([30.0, 30.5, 60.5, 100.5]), low_high)
    assert (high - low > 1).all()  # D12: nothing falls between bands


def test_calibration_uses_the_finite_sample_rank():
    errors = np.arange(1.0, 100.0)
    assert calibrate(errors, np.zeros(99))["half_width"] == 90
    with pytest.raises(ValueError):
        calibrate(errors[:5], np.zeros(5))


def test_backtest_measures():
    def engine(unit, urgent_from, life=100):
        cycle = np.arange(1, life + 1)
        return pd.DataFrame({"fleet": "FD001", "unit": unit, "cycle": cycle, "left": life - cycle,
                             "p": np.where(cycle >= urgent_from, "HIGH", "NONE")})
    rows = pd.concat([engine(1, 85), engine(2, 95), engine(3, 30), engine(4, 1000)], ignore_index=True)
    table = backtest.engine_table(rows, rows["p"])
    assert table["lead"].tolist()[:3] == [15, 5, 70] and np.isnan(table["lead"].iloc[3])
    s = backtest.summarise(table)
    assert (s["missed_warnings"], s["early_interventions"]) == (2, 1)
    assert s["useful_life_wasted_mean"] == 30
    assert s["priority_changes_per_1000_cycles"] == s["alerts_per_1000_cycles"] == 7.5


def test_miss_rate_limit_matches_the_specification():
    assert 0.0355 < backtest.upper_miss_rate(0, 81) < 0.0365  # "below 3.6%", section 6.1
