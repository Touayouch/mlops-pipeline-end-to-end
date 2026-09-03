"""Preprocessing pipeline.

Kept as a ColumnTransformer built from dtype selectors rather than a hardcoded
column list: the current dataset is fully numeric, but this way swapping in a
dataset with categorical columns does not mean rewriting this file.
"""

import logging

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

log = logging.getLogger(__name__)


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_include=["object", "category"])),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def save_preprocessor(preprocessor, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
    log.info("saved preprocessor to %s", path)


def feature_names(preprocessor) -> list[str]:
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:  # not fitted yet, or a transformer without the method
        return []


def as_frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    """Build a DataFrame with the exact column order the model was fitted on.

    Missing keys become NaN and are handled by the imputer, extra keys are
    dropped - the API relies on this to stay forgiving with payloads.
    """
    return pd.DataFrame(rows).reindex(columns=columns)
