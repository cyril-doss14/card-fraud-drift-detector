# Card-fraud detector with drift checks

A gradient-boosted fraud model on real card transactions, with the alert threshold chosen by **cost** instead of a default 0.5, and a **PSI drift report** so you can see when the model's world has moved.

It builds on the PSI monitoring from my credit-risk scorecard work and applies it to a fraud problem with a 0.17% positive rate.

## What it does

1. **Data**: the public credit-card fraud dataset (284,807 transactions, 492 frauds) from OpenML, downloaded automatically.
2. **Split by time**, never at random: train on the first 60% of the two days, choose the threshold on the next 20%, score on the last 20%.
3. **Models**: a class-weighted logistic regression baseline and LightGBM with `scale_pos_weight` for the imbalance.
4. **Threshold by cost**: every alert costs £5 of analyst time; every missed fraud costs its transaction amount. The threshold that minimises total cost on the validation period is used on the test period.
5. **Drift**: PSI for every feature and for the model score, train period vs test period (< 0.1 stable, 0.1–0.25 watch, > 0.25 shifted).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
make setup     # install requirements
make data      # download the dataset to data/raw/
make run       # train, evaluate, write results/ and update this README
make test      # unit tests
```

Outputs: `results/metrics.json`, `results/drift.csv`, `results/curves.png`, `results/REPORT.md`.

## Results

<!-- RESULTS:START -->
_Run `make run` to fill this section with the numbers from your machine._
<!-- RESULTS:END -->

## Why PR-AUC and cost, not accuracy

With 0.17% fraud, a model that says "never fraud" is 99.8% accurate and useless. PR-AUC measures how well frauds are ranked above legitimate payments, and the cost view answers the question a fraud team actually asks: how many alerts can we afford, and what do we lose by missing the rest?

## Project layout

```
src/data.py       download, load, time split
src/model.py      logistic regression baseline, LightGBM
src/threshold.py  cost function and threshold search
src/drift.py      PSI and the drift table
src/run.py        end-to-end run and report
tests/            unit tests and a synthetic end-to-end test
```

## Data

Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced Classification* (2015); dataset on OpenML (id 1597), originally from the ULB Machine Learning Group. Features V1–V28 are anonymised PCA components.
