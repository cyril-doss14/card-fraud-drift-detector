"""Baseline and gradient-boosted fraud models."""
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def baseline():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def gbm(y_train):
    pos = max(int(np.sum(y_train)), 1)
    neg = len(y_train) - pos
    return lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        scale_pos_weight=neg / pos,  # handles the 0.17% fraud rate
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )
