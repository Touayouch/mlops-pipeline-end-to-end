"""FastAPI service exposing the trained model."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import load_params, resolve
from src.models.predict import ModelNotTrained, load_model, predict
from src.monitoring import db

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

params = load_params()


class PredictRequest(BaseModel):
    """Two accepted shapes.

    Either a flat list of values in the training column order:
        {"features": [17.99, 10.38, ...]}
    or named records, which is safer because the order does not matter:
        {"records": [{"mean_radius": 17.99, ...}]}
    """

    features: list[float] | None = None
    records: list[dict[str, float]] | None = None

    @model_validator(mode="after")
    def exactly_one(self):
        if (self.features is None) == (self.records is None):
            raise ValueError("provide either 'features' or 'records', not both")
        return self


class Prediction(BaseModel):
    label: int
    probability: float | None = None


class PredictResponse(BaseModel):
    # pydantic reserves the "model_" prefix, and model_name reads better than
    # the alternatives here
    model_config = ConfigDict(protected_namespaces=())

    predictions: list[Prediction]
    model_name: str | None = None
    latency_ms: float = Field(..., description="server side, model call included")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.conn = db.connect(resolve(params["monitoring"]["db_path"]))
    try:
        _, app.state.metadata = load_model()
        app.state.ready = True
    except ModelNotTrained as exc:
        # the container can still boot, /health will say it is not ready
        log.warning("%s", exc)
        app.state.metadata = {}
        app.state.ready = False
    yield
    app.state.conn.close()


app = FastAPI(
    title="MLOps pipeline API",
    description="Serves the model picked by src/models/train.py",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok" if app.state.ready else "model not loaded",
        "model": app.state.metadata.get("best_model"),
        "predictions_logged": db.count(app.state.conn),
    }


@app.get("/metadata")
def metadata():
    if not app.state.ready:
        raise HTTPException(503, "no model loaded, train one first")
    return app.state.metadata


@app.post("/predict", response_model=PredictResponse)
def run_prediction(req: PredictRequest):
    if not app.state.ready:
        raise HTTPException(503, "no model loaded, train one first")

    columns = app.state.metadata.get("features", [])
    if req.records is not None:
        records = req.records
    else:
        if len(req.features) != len(columns):
            raise HTTPException(
                422, f"expected {len(columns)} features, got {len(req.features)}"
            )
        records = [dict(zip(columns, req.features, strict=True))]

    started = time.perf_counter()
    try:
        results = predict(records)
    except Exception as exc:
        log.exception("prediction failed")
        raise HTTPException(500, f"prediction failed: {exc}") from exc
    latency_ms = (time.perf_counter() - started) * 1000

    model_name = app.state.metadata.get("best_model")
    for record, result in zip(records, results, strict=True):
        db.log_prediction(app.state.conn, record, result, model_name, latency_ms)

    return PredictResponse(
        predictions=results, model_name=model_name, latency_ms=round(latency_ms, 2)
    )


@app.get("/monitoring/recent")
def monitoring_recent(limit: int = 20):
    return {"count": db.count(app.state.conn), "rows": db.recent(app.state.conn, limit)}
