"""Train a few candidate models, log everything to MLflow, keep the best one."""

import argparse
import json
import logging
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import load_params, resolve, tracking_uri
from src.data.make_dataset import read_split
from src.features.build_features import build_preprocessor

log = logging.getLogger(__name__)


def candidates(params: dict) -> dict:
    cfg = params["train"]["models"]
    seed = params["seed"]
    return {
        "logreg": LogisticRegression(random_state=seed, **cfg["logreg"]),
        "random_forest": RandomForestClassifier(
            random_state=seed, n_jobs=-1, **cfg["random_forest"]
        ),
        "hist_gb": HistGradientBoostingClassifier(random_state=seed, **cfg["hist_gb"]),
    }


def log_sklearn_model(pipe, X_train) -> None:
    """mlflow 3 renamed log_model's artifact_path to name, support both."""
    signature = infer_signature(X_train, pipe.predict(X_train))
    kwargs = dict(
        signature=signature,
        input_example=X_train.head(3),
        # skops refuses to serialise anything not on this list; dtypes come
        # from the fitted imputer and scaler, they are safe to load back
        skops_trusted_types=["numpy.dtype"],
    )
    major = int(mlflow.__version__.split(".")[0])
    if major >= 3:
        mlflow.sklearn.log_model(pipe, name="model", **kwargs)
    else:
        mlflow.sklearn.log_model(pipe, artifact_path="model", **kwargs)


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    scores = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
    }
    # not every classifier exposes probabilities, so guard the AUC
    if hasattr(model, "predict_proba"):
        scores["roc_auc"] = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    return scores


def train_one(name, estimator, params, X_train, X_test, y_train, y_test) -> tuple[Pipeline, dict]:
    pipe = Pipeline([("prep", build_preprocessor(X_train)), ("clf", estimator)])

    cv = StratifiedKFold(
        n_splits=params["train"]["cv_folds"], shuffle=True, random_state=params["seed"]
    )
    cv_scores = cross_val_score(
        pipe, X_train, y_train, cv=cv, scoring=params["train"]["selection_metric"], n_jobs=-1
    )

    pipe.fit(X_train, y_train)
    metrics = evaluate(pipe, X_test, y_test)
    metrics["cv_mean"] = float(np.mean(cv_scores))
    metrics["cv_std"] = float(np.std(cv_scores))

    with mlflow.start_run(run_name=name):
        mlflow.log_params({"model": name, **estimator.get_params(deep=False)})
        mlflow.log_metrics(metrics)
        log_sklearn_model(pipe, X_train)

    log.info(
        "%-14s cv=%.4f (+/-%.4f)  test_%s=%.4f",
        name,
        metrics["cv_mean"],
        metrics["cv_std"],
        params["train"]["selection_metric"],
        metrics.get(params["train"]["selection_metric"], float("nan")),
    )
    return pipe, metrics


def main(params_path: str | None = None) -> dict:
    params = load_params(params_path)
    mlflow.set_tracking_uri(tracking_uri(params))
    mlflow.set_experiment(params["mlflow"]["experiment"])

    X_train, X_test, y_train, y_test = read_split(params)
    metric = params["train"]["selection_metric"]

    results = {}
    fitted = {}
    for name, estimator in candidates(params).items():
        pipe, metrics = train_one(
            name, estimator, params, X_train, X_test, y_train, y_test
        )
        results[name] = metrics
        fitted[name] = pipe

    best = max(results, key=lambda n: results[n]["cv_mean"])
    log.info("best model: %s (%s=%.4f)", best, metric, results[best]["cv_mean"])

    model_path = resolve(params["paths"]["model_file"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best], model_path)

    metadata = {
        "best_model": best,
        "selection_metric": metric,
        "metrics": results,
        "features": list(X_train.columns),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(resolve(params["paths"]["metadata_file"]), "w") as f:
        json.dump(metadata, f, indent=2)

    log.info("saved %s to %s", best, model_path)
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=None)
    main(ap.parse_args().params)
