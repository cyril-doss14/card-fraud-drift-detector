# Card Fraud Detection and Threshold Stability

A chronological fraud benchmark comparing model ranking, simulated review costs and score drift.

## Key results

<!-- KEY:START -->
| Metric | Value |
|---|---:|
| Selected LightGBM threshold | 0.50 |
| Stability rule holdout cost | 3,241 |
| Old pooled rule holdout cost | 3,513 |
| LightGBM average precision | 0.777 |
<!-- KEY:END -->

![Holdout precision-recall and validation cost](results/curves.png)

[![GitHub Actions](https://github.com/cyril-doss14/card-fraud-drift-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/cyril-doss14/card-fraud-drift-detector/actions/workflows/ci.yml) ![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB) [![MIT licence](https://img.shields.io/badge/Licence-MIT-28704A)](LICENSE)

### Demo preview

![Streamlit demo displaying the threshold cost curve and drift table](docs/demo.png)

Install with `python -m pip install -r app/requirements.txt` and run `streamlit run app/streamlit_app.py`. The app uses the committed validation and test score exports. `make run` regenerates them. See [data provenance and licensing](app/data/README.md).

## Problem

Choose an alert threshold that holds up across validation periods.

## Data

The [ULB card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) supplies anonymised transactions, a time field and fraud labels.

## Approach

Train logistic regression and LightGBM on the earliest transactions. Divide validation into chronological blocks. Keep the standard threshold unless a candidate and its neighbours reduce simulated cost in every block by the required margin. Compare the stability rule with pooled tuning on the holdout.

## Results

<!-- RESULTS:START -->
| | Logistic regression | LightGBM |
|---|---:|---:|
| PR-AUC | 0.744 | 0.777 |
| ROC-AUC | 0.982 | 0.908 |

The block-stability rule selected **0.50**. The previous pooled validation rule selected **0.02** and cost **3,513** on the same holdout. The cost model charges 5 units per review and the transaction amount per missed fraud.

At that threshold on the test period: 71 alerts, 56 of 75 frauds caught (precision 78.9%, recall 74.7%).
Simulated test cost: **3,241** at the stability-checked LightGBM threshold, **3,241** at LightGBM's 0.5 threshold and **7,729** without alerts.

For a second cost baseline, logistic regression used the same validation-only stability rule. Its validation cost was 4,974, compared with 4,769 for LightGBM. The validation rule selects **LightGBM**. Logistic regression's tuned test cost was **3,867**. The reported costs come from the simulation.

Score PSI, train vs test: **0.008**. Most shifted features:

| feature   |      psi | status   |
|:----------|---------:|:---------|
| V1        | 1.46331  | shifted  |
| V3        | 1.06164  | shifted  |
| V28       | 0.716206 | shifted  |
| V11       | 0.442425 | shifted  |
| V25       | 0.362998 | shifted  |
<!-- RESULTS:END -->

## What I'd do next

Repeat on independent later transaction periods and under a range of review-cost assumptions.

## How to run

The run downloads the public ULB archive if a CSV with the original time field is missing.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make setup
make run
make test
```

Metrics and charts go to `results/`. Runs update the results in this README.

## What I learned

- I learned that the minimum of a pooled validation curve can overfit a short window.
- I compare against the default policy in each time block before changing the threshold.
- I report ranking quality and alert costs separately because they answer different questions.
