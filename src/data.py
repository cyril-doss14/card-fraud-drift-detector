"""Download and load the public ULB credit-card fraud dataset from the Kaggle archive.

284,807 card transactions made by European cardholders over two days in
September 2013; 492 are fraud (0.17%). Features V1-V28 are PCA components,
plus Time (seconds from the first transaction) and Amount.
"""
from pathlib import Path
import shutil
from tempfile import TemporaryFile
from zipfile import ZipFile

import requests

import pandas as pd

RAW = Path("data/raw/creditcard.csv")


def download(path: Path = RAW) -> Path:
    if path.exists() and "Time" in pd.read_csv(path, nrows=0).columns:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://api.kaggle.com/v1/datasets/download/mlg-ulb/creditcardfraud"
    temporary_csv = path.with_suffix(".csv.part")
    try:
        headers = {"Accept": "application/zip, */*", "User-Agent": "card-fraud-drift-detector/1.0"}
        with TemporaryFile() as archive, requests.get(
            url, headers=headers, stream=True, timeout=(20, 120)
        ) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                archive.write(chunk)
            with ZipFile(archive) as zipped, zipped.open("creditcard.csv") as source:
                with temporary_csv.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
        if "Time" not in pd.read_csv(temporary_csv, nrows=0).columns:
            raise ValueError("The dataset archive did not include the Time column")
        temporary_csv.replace(path)
    finally:
        temporary_csv.unlink(missing_ok=True)
    return path


def load(path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Class"] = df["Class"].astype(int)
    if "Time" not in df:
        raise ValueError("Time is required for chronological splits. Run make data to refresh the CSV.")
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def time_split(df: pd.DataFrame, train=0.6, valid=0.2):
    """Split by time, never at random: the model is always scored on the future."""
    n = len(df)
    a, b = int(n * train), int(n * (train + valid))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


if __name__ == "__main__":
    print(f"Saved to {download()}")
