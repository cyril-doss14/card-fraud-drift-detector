"""Train, pick the threshold by cost, check drift, and write the report."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from .data import RAW, download, load, time_split
from .drift import drift_table, psi
from .model import FEATURES, baseline, gbm
from .readme import put_results
from .threshold import best_threshold, cost_at, stable_threshold

OUT = Path("results")


def main(df=None, review_cost=5.0, write_readme=True):
    OUT.mkdir(exist_ok=True)
    if df is None:
        download()
        df = load(RAW)
    tr, va, te = time_split(df)
    X = lambda d: d[FEATURES]

    base = baseline().fit(X(tr), tr["Class"])
    model = gbm(tr["Class"]).fit(X(tr), tr["Class"])

    pv, pt = model.predict_proba(X(va))[:, 1], model.predict_proba(X(te))[:, 1]
    pbv, pb = base.predict_proba(X(va))[:, 1], base.predict_proba(X(te))[:, 1]
    pooled_t, _, _, _ = best_threshold(va["Class"], pv, va["Amount"], review_cost)
    t, gbm_valid_cost, grid, costs = stable_threshold(va["Class"], pv, va["Amount"], review_cost)
    tb, base_valid_cost, _, _ = stable_threshold(va["Class"], pbv, va["Amount"], review_cost)
    base_test_cost = cost_at(te["Class"], pb, tb, te["Amount"], review_cost)
    selected = "logistic regression" if base_valid_cost < gbm_valid_cost else "LightGBM"

    flag = pt >= t
    y = te["Class"].to_numpy()
    m = {
        "rows": {"train": len(tr), "valid": len(va), "test": len(te)},
        "fraud_rate_test": float(y.mean()),
        "pr_auc": {"baseline_logreg": float(average_precision_score(y, pb)), "lightgbm": float(average_precision_score(y, pt))},
        "roc_auc": {"baseline_logreg": float(roc_auc_score(y, pb)), "lightgbm": float(roc_auc_score(y, pt))},
        "threshold": {"chosen_on_valid": t, "pooled_validation_threshold": pooled_t, "review_cost": review_cost},
        "test_at_threshold": {
            "alerts": int(flag.sum()),
            "fraud_caught": int((flag & (y == 1)).sum()),
            "fraud_total": int(y.sum()),
            "precision": float((flag & (y == 1)).sum() / max(flag.sum(), 1)),
            "recall": float((flag & (y == 1)).sum() / max(y.sum(), 1)),
            "cost_gbp": cost_at(y, pt, t, te["Amount"], review_cost),
            "cost_at_0_5_gbp": cost_at(y, pt, 0.5, te["Amount"], review_cost),
            "pooled_threshold_test_cost": cost_at(y, pt, pooled_t, te["Amount"], review_cost),
            "cost_no_model_gbp": float(te.loc[te["Class"] == 1, "Amount"].sum()),
        },
        "policy_comparison": {
            "selected_on_validation": selected,
            "lightgbm_validation_cost": gbm_valid_cost,
            "logreg_validation_cost": base_valid_cost,
            "logreg_validation_threshold": tb,
            "logreg_test_cost": base_test_cost,
        },
        "score_psi_train_vs_test": psi(model.predict_proba(X(tr))[:, 1], pt),
    }
    drift = drift_table(tr, te, FEATURES)
    drift.to_csv(OUT / "drift.csv", index=False)
    if write_readme:
        demo = Path("app/data")
        demo.mkdir(parents=True, exist_ok=True)
        for split, frame, lightgbm, logistic in (("validation", va, pv, pbv), ("test", te, pt, pb)):
            pd.DataFrame({"y": frame["Class"], "amount": frame["Amount"],
                          "p_lgbm": lightgbm, "p_logreg": logistic}).to_csv(
                demo / f"{split}.csv.gz", index=False)
        drift.to_csv(demo / "drift.csv", index=False)
        (demo / "policy.json").write_text(json.dumps({
            "LightGBM": t, "Logistic regression": tb, "review_cost": review_cost,
        }, indent=2))
    (OUT / "metrics.json").write_text(json.dumps(m, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, p in [("Logistic regression", pb), ("LightGBM", pt)]:
        pr, rc, _ = precision_recall_curve(y, p)
        ax[0].plot(rc, pr, label=name)
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall on the test period")
    ax[0].legend()
    ax[1].plot(grid, costs)
    ax[1].axvline(t, ls="--", c="k")
    ax[1].set(xlabel="Threshold", ylabel="Simulated cost", title="Validation cost by threshold")
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=150)

    T = m["test_at_threshold"]
    report = f"""### Results (test period, last 20% of time)

| | Logistic regression | LightGBM |
|---|---:|---:|
| PR-AUC | {m['pr_auc']['baseline_logreg']:.3f} | {m['pr_auc']['lightgbm']:.3f} |
| ROC-AUC | {m['roc_auc']['baseline_logreg']:.3f} | {m['roc_auc']['lightgbm']:.3f} |

The block-stability rule selected **{t:.2f}**. The previous pooled validation rule selected **{pooled_t:.2f}** and cost **{T['pooled_threshold_test_cost']:,.0f}** on the same holdout. The cost model charges {review_cost:.0f} units per review and the transaction amount per missed fraud.

At that threshold on the test period: {T['alerts']} alerts, {T['fraud_caught']} of {T['fraud_total']} frauds caught (precision {T['precision']:.1%}, recall {T['recall']:.1%}).
Simulated test cost: **{T['cost_gbp']:,.0f}** at the stability-checked LightGBM threshold, **{T['cost_at_0_5_gbp']:,.0f}** at LightGBM's 0.5 threshold and **{T['cost_no_model_gbp']:,.0f}** without alerts.

For a second cost baseline, logistic regression used the same validation-only stability rule. Its validation cost was {base_valid_cost:,.0f}, compared with {gbm_valid_cost:,.0f} for LightGBM. The validation rule selects **{selected}**. Logistic regression's tuned test cost was **{base_test_cost:,.0f}**. The reported costs come from the simulation.

Score PSI, train vs test: **{m['score_psi_train_vs_test']:.3f}**. Most shifted features:

{drift.head(5).to_markdown(index=False)}

![curves](results/curves.png)
"""
    (OUT / "REPORT.md").write_text(report)
    if write_readme:
        put_results(report)
    return m


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
