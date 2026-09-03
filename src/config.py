"""Small helper so every script reads its settings from params.yaml."""

from pathlib import Path
import os

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_params(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "params.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(rel_path: str | Path) -> Path:
    """Turn a path from params.yaml into an absolute one.

    Everything in the config is relative to the repo root, otherwise paths break
    depending on where you launch the script from (and they did, twice).
    """
    p = Path(rel_path)
    return p if p.is_absolute() else ROOT / p


def tracking_uri(params: dict) -> str:
    # env var wins so the CI and docker-compose can point somewhere else
    env = os.getenv("MLFLOW_TRACKING_URI")
    if env:
        return env
    uri = params["mlflow"]["tracking_uri"]
    if uri.startswith("file:"):
        return "file:" + str(resolve(uri[len("file:"):]))
    return uri
