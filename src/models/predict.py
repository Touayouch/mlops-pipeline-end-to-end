"""Load the trained pipeline and run predictions on incoming records."""

import json
import logging
from functools import lru_cache

import joblib

from src.config import load_params, resolve
from src.features.build_features import as_frame

log = logging.getLogger(__name__)


class ModelNotTrained(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_model(params_path: str | None = None):
    """Return (pipeline, metadata). Cached, the API calls this on every request."""
    params = load_params(params_path)
    model_path = resolve(params["paths"]["model_file"])
    meta_path = resolve(params["paths"]["metadata_file"])

    if not model_path.exists():
        raise ModelNotTrained(
            f"no model at {model_path} - run `python -m src.models.train` first"
        )

    pipeline = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    log.info(
        "loaded %s trained on %s",
        metadata.get("best_model", "?"),
        metadata.get("trained_at", "?"),
    )
    return pipeline, metadata


def predict(records: list[dict], params_path: str | None = None) -> list[dict]:
    pipeline, metadata = load_model(params_path)
    features = metadata.get("features") or list(records[0].keys())

    X = as_frame(records, features)
    labels = pipeline.predict(X)

    if hasattr(pipeline, "predict_proba"):
        probas = pipeline.predict_proba(X)[:, 1]
    else:
        probas = [None] * len(labels)

    return [
        {"label": int(label), "probability": None if p is None else float(p)}
        for label, p in zip(labels, probas, strict=True)
    ]


if __name__ == "__main__":
    # quick manual check: predict on the first row of the test split
    import pandas as pd

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    params = load_params()
    test = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    row = test.drop(columns=["target"]).iloc[0].to_dict()
    print(predict([row]), "actual:", int(test["target"].iloc[0]))
