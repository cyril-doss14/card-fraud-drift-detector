"""Download and load the public credit-card fraud dataset (OpenML id 1597).

284,807 card transactions made by European cardholders over two days in
September 2013; 492 are fraud (0.17%). Features V1-V28 are PCA components,
plus Time (seconds from the first transaction) and Amount.
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/creditcard.csv")


def download(path: Path = RAW) -> Path:
    from sklearn.datasets import fetch_openml

    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    df = fetch_openml(data_id=1597, as_frame=True, parser="auto").frame
    df["Class"] = df["Class"].astype(int)
    df.to_csv(path, index=False)
    return path


def load(path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Class"] = df["Class"].astype(int)
    return df.sort_values("Time").reset_index(drop=True)


def time_split(df: pd.DataFrame, train=0.6, valid=0.2):
    """Split by time, never at random: the model is always scored on the future."""
    n = len(df)
    a, b = int(n * train), int(n * (train + valid))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


if __name__ == "__main__":
    print(f"Saved to {download()}")
