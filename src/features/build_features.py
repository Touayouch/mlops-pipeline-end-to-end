"""Preprocessing pipeline.

Column groups are derived from the dtypes of the training frame rather than
hardcoded: the current dataset is fully numeric, but swapping in one with
categorical columns does not mean rewriting this file.

The groups are resolved once, at build time, and stored as plain lists. Using
make_column_selector here would keep a callable inside the fitted transformer,
which mlflow's skops serializer rejects as an untrusted type.
"""

import logging

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

log = logging.getLogger(__name__)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    log.debug("%d numeric / %d categorical columns", len(numeric_cols), len(categorical_cols))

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
            ("num", numeric, numeric_cols),
            ("cat", categorical, categorical_cols),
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
