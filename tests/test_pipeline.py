import numpy as np
import pandas as pd
import pytest

from src.data.make_dataset import TARGET, load_raw, split
from src.features.build_features import as_frame, build_preprocessor
from src.models.predict import predict


def test_raw_columns_have_no_spaces():
    df = load_raw()
    assert TARGET in df.columns
    assert not any(" " in c for c in df.columns)
    assert len(df) == 569


def test_split_is_stratified():
    df = load_raw()
    X_train, X_test, y_train, y_test = split(df, test_size=0.2, seed=42)

    assert len(X_train) + len(X_test) == len(df)
    assert len(X_test) == pytest.approx(len(df) * 0.2, abs=1)
    # class balance should survive the split
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)


def test_split_is_reproducible():
    df = load_raw()
    first = split(df, 0.2, 42)[0].index.tolist()
    second = split(df, 0.2, 42)[0].index.tolist()
    assert first == second


def test_preprocessor_scales_and_imputes():
    df = load_raw().drop(columns=[TARGET])
    df.iloc[0, 0] = np.nan  # imputer should deal with this

    out = build_preprocessor(df).fit_transform(df)

    assert out.shape[0] == len(df)
    assert not np.isnan(out).any()
    # standard scaler, so columns are centred
    assert np.allclose(out.mean(axis=0), 0, atol=1e-6)


def test_as_frame_reorders_and_fills():
    columns = ["a", "b", "c"]
    out = as_frame([{"c": 3, "a": 1, "extra": 99}], columns)

    assert list(out.columns) == columns
    assert out.loc[0, "a"] == 1
    assert pd.isna(out.loc[0, "b"])  # missing key -> imputed later
    assert "extra" not in out.columns


def test_training_writes_usable_metadata(trained_model, params):
    import json

    from src.config import resolve

    metadata = json.loads(resolve(params["paths"]["metadata_file"]).read_text())

    assert trained_model.exists()
    assert metadata["best_model"] in {"logreg", "random_forest", "hist_gb"}
    assert len(metadata["features"]) == 30
    # the dataset is an easy one, anything below this means something broke
    assert metadata["metrics"][metadata["best_model"]]["roc_auc"] > 0.95


def test_predict_on_a_real_row(trained_model, params):
    from src.config import resolve

    test = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    rows = test.drop(columns=[TARGET]).head(5).to_dict(orient="records")

    results = predict(rows)

    assert len(results) == 5
    assert all(r["label"] in (0, 1) for r in results)
    assert all(0.0 <= r["probability"] <= 1.0 for r in results)
