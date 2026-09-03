# mlops-pipeline-end-to-end

An end to end ML pipeline: data prep, training with experiment tracking, model
selection, a REST API to serve the winner, Docker packaging and a CI workflow
that retrains and tests on every push.

The model itself is deliberately boring. The dataset (Wisconsin breast cancer,
569 rows, bundled with scikit-learn) is easy and needs no download, which keeps
the focus on the plumbing: reproducible preprocessing, tracked runs, a
versioned artifact, and a service that logs what it predicts.

## Architecture

```
             params.yaml            (single source of settings)
                  |
    +-------------+-------------------------------+
    |             |                               |
 make_dataset -> build_features -> train.py ---> MLflow  (runs, metrics, artifacts)
    |                                  |
 data/processed                   models/model.joblib
 train.csv / test.csv             models/metadata.json
                                       |
                                   predict.py
                                       |
                                   api/main.py  --> POST /predict
                                       |
                              data/predictions.db  (sqlite prediction log)
```

Three candidates are trained and compared by 5-fold cross validated ROC AUC:
logistic regression, random forest, and histogram gradient boosting. The best
one is written to `models/` along with the metrics of all three, and the API
serves whatever is in there.

## Layout

```
src/data/make_dataset.py       load the dataset, stratified train/test split
src/features/build_features.py ColumnTransformer (impute + scale / one hot)
src/models/train.py            train the candidates, log to MLflow, keep the best
src/models/predict.py          load the artifact and run predictions
src/monitoring/db.py           sqlite prediction log
api/main.py                    FastAPI service
tests/                         pipeline and API tests
.github/workflows/ci.yml       train -> test -> build image
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.data.make_dataset   # writes data/processed/{train,test}.csv
python -m src.models.train        # trains, logs to ./mlruns, saves models/
```

Browse the runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

MLflow 3 put the plain `./mlruns` file store in maintenance mode, so runs go to
sqlite. Artifacts still land in `./mlartifacts`.

Serve the model:

```bash
uvicorn api.main:app --reload
```

### Calling the API

Named features, order does not matter:

```bash
curl -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"records": [{"mean_radius": 17.99, "mean_texture": 10.38}]}'
```

Or a flat list in the training column order (see `GET /metadata`):

```bash
curl -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"features": [17.99, 10.38, 122.8, 1001.0, "...30 values..."]}'
```

| Endpoint | What it does |
| --- | --- |
| `GET /health` | service status, loaded model, number of logged predictions |
| `GET /metadata` | training metrics, feature order, timestamp |
| `POST /predict` | prediction + probability, logged to sqlite |
| `GET /monitoring/recent` | last N predictions with their latency |

Missing keys in a `records` payload are imputed rather than rejected, unknown
keys are dropped.

## Docker

```bash
docker compose run --rm trainer   # first run only, produces models/
docker compose up                 # api on :8000, mlflow on :5000
```

The model is mounted from `./models`, not baked into the image, so retraining
does not mean rebuilding.

## Tests

```bash
pytest
```

The suite trains a model once per session if `models/model.joblib` is missing,
so a clean checkout works with no setup beyond `pip install`.

## Results

455 training rows, 114 test rows. `cv roc_auc` is the 5-fold cross validated
score on the training split and is what model selection uses; the rest is
measured on the held out test split.

| model | cv roc_auc | accuracy | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| logreg **(shipped)** | 0.9959 | 0.9825 | 0.9861 | 0.9861 | 0.9861 |
| random_forest | 0.9904 | 0.9561 | 0.9589 | 0.9722 | 0.9655 |
| hist_gb | 0.9942 | 0.9649 | 0.9595 | 0.9861 | 0.9726 |

## Notes / TODO

- The sqlite log grows forever, no rotation yet.
- No drift detection, the monitoring is really just a prediction log.
- Hyperparameters live in `params.yaml` and are not tuned, a grid search would
  be the obvious next step.
