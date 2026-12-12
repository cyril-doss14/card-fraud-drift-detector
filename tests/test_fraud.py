import numpy as np
import pandas as pd

from src.drift import drift_table, psi
from src.model import FEATURES
from src.threshold import best_threshold, cost_at


def test_psi_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6


def test_psi_grows_with_shift():
    r = np.random.default_rng(1)
    a = r.normal(size=5000)
    assert psi(a, a + 0.1) < psi(a, a + 1.0)
    assert psi(a, a + 1.0) > 0.25


def test_cost_counts_reviews_and_missed_fraud():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.0])
    amt = np.array([100, 10, 50, 5])
    # flags rows 0 and 1 (2 reviews x 5) and misses row 2 (50)
    assert cost_at(y, p, 0.5, amt, review_cost=5) == 60


def test_best_threshold_beats_extremes():
    r = np.random.default_rng(2)
    y = (r.random(3000) < 0.05).astype(int)
    p = np.clip(y * 0.6 + r.random(3000) * 0.5, 0, 1)
    amt = r.gamma(2, 50, 3000)
    t, c, *_ = best_threshold(y, p, amt)
    assert c <= cost_at(y, p, 0.01, amt) and c <= cost_at(y, p, 0.99, amt)


def test_end_to_end_on_synthetic(tmp_path, monkeypatch):
    from sklearn.datasets import make_classification

    from src import run

    X, y = make_classification(n_samples=4000, n_features=29, weights=[0.97], random_state=0)
    df = pd.DataFrame(X, columns=FEATURES)
    df["Amount"] = np.abs(df["Amount"]) * 80
    df["Class"] = y
    df["Time"] = np.arange(len(df))
    monkeypatch.chdir(tmp_path)
    m = run.main(df, write_readme=False)
    assert 0 <= m["pr_auc"]["lightgbm"] <= 1
    assert (tmp_path / "results" / "REPORT.md").exists()


def test_threshold_stability_rejects_a_short_lived_cost_win():
    from src.threshold import best_threshold, stable_threshold

    y = [1, 0, 0, 0] * 4
    scores = [0.2] * 16
    amounts = [200, 1, 1, 1] + [6, 1, 1, 1] * 3
    assert best_threshold(y, scores, amounts)[0] < 0.5
    assert stable_threshold(y, scores, amounts)[0] == 0.5
