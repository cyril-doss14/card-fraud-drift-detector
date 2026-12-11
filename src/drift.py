"""Population Stability Index (PSI) for features and model scores."""
import numpy as np
import pandas as pd


def psi(expected, actual, bins: int = 10, eps: float = 1e-6) -> float:
    """PSI of `actual` against `expected`, with bins cut on expected's quantiles.

    Rule of thumb: < 0.1 stable, 0.1-0.25 some shift, > 0.25 significant shift.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, cols) -> pd.DataFrame:
    rows = [{"feature": c, "psi": psi(ref[c], cur[c])} for c in cols]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False)
    out["status"] = pd.cut(out["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "watch", "shifted"])
    return out.reset_index(drop=True)
