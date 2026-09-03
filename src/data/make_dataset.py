"""Load the raw dataset and write a train/test split to disk.

We use the Wisconsin breast cancer dataset that ships with scikit-learn. It is
small and bundled with the library, so the pipeline runs without downloading
anything - which is the point here, the interesting part is the plumbing around
the model, not the model itself.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import load_params, resolve

log = logging.getLogger(__name__)

TARGET = "target"


def load_raw() -> pd.DataFrame:
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    # column names come with spaces ("mean radius"), which is a pain in JSON
    # payloads later on
    df.columns = [c.replace(" ", "_") for c in df.columns]
    return df


def split(df: pd.DataFrame, test_size: float, seed: int):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def main(params_path: str | None = None) -> None:
    params = load_params(params_path)
    raw_dir = resolve(params["data"]["raw_dir"])
    out_dir = resolve(params["data"]["processed_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw()
    df.to_csv(raw_dir / "breast_cancer.csv", index=False)

    X_train, X_test, y_train, y_test = split(
        df, params["data"]["test_size"], params["seed"]
    )

    X_train.assign(**{TARGET: y_train}).to_csv(out_dir / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(out_dir / "test.csv", index=False)

    log.info("wrote %d train rows and %d test rows to %s", len(X_train), len(X_test), out_dir)


def read_split(params: dict):
    """Used by the training script and the tests."""
    out_dir = resolve(params["data"]["processed_dir"])
    train = pd.read_csv(out_dir / "train.csv")
    test = pd.read_csv(out_dir / "test.csv")
    return (
        train.drop(columns=[TARGET]),
        test.drop(columns=[TARGET]),
        train[TARGET],
        test[TARGET],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=None)
    main(ap.parse_args().params)
