import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"


@st.cache_data
def load(split):
    return pd.read_csv(DATA / f"{split}.csv.gz")


def evaluate(frame, score, threshold, review):
    fraud = frame.y == 1
    alert = frame[score] >= threshold
    caught = int((fraud & alert).sum())
    alerts, total = int(alert.sum()), int(fraud.sum())
    return alerts, caught, total, alerts * review + frame.loc[fraud & ~alert, "amount"].sum()


st.set_page_config(page_title="Card fraud and drift", layout="wide")
st.title("Card fraud and drift")
st.caption("Explore historical validation and holdout scores under an illustrative review-cost model.")
if not (DATA / "policy.json").exists():
    st.info("Run make run to generate the score files.")
    st.stop()
policy = json.loads((DATA / "policy.json").read_text())
inputs = st.columns(2)
model = inputs[0].selectbox("Model", ["LightGBM", "Logistic regression"])
split = inputs[1].selectbox("Evaluation period", ["test", "validation"])
controls = st.columns(2)
review = controls[0].slider("Review cost per alert", 0.0, 50.0, float(policy["review_cost"]), 0.5)
threshold = controls[1].slider("Alert threshold", 0.0, 1.0, float(policy[model]), 0.01, key=model)
frame = load(split)
score = "p_lgbm" if model == "LightGBM" else "p_logreg"
alerts, caught, total, cost = evaluate(frame, score, threshold, review)
baseline = frame.loc[frame.y == 1, "amount"].sum()
metrics = st.columns(5)
metrics[0].metric("Alerts", f"{alerts:,}")
metrics[1].metric("Frauds caught", f"{caught:,} / {total:,}")
metrics[2].metric("Precision", f"{caught / alerts:.1%}" if alerts else "Undefined")
metrics[3].metric("Recall", f"{caught / total:.1%}" if total else "Undefined")
metrics[4].metric("Simulated cost", f"{cost:,.2f}")
st.write(f"No-alert cost: **{baseline:,.2f}** units. Validation-selected threshold: **{policy[model]:.2f}**.")
curve = pd.DataFrame({"Threshold": np.linspace(0, 1, 101)})
curve["Cost"] = [evaluate(frame, score, value, review)[-1] for value in curve.Threshold]
line = alt.Chart(curve).mark_line().encode(x="Threshold:Q", y="Cost:Q")
selected = alt.Chart(pd.DataFrame({"Threshold": [threshold]})).mark_rule(color="#e45756").encode(x="Threshold:Q")
st.altair_chart(line + selected)
st.subheader("Input drift (training vs test)")
st.dataframe(pd.read_csv(DATA / "drift.csv"), hide_index=True)
