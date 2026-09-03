import os

import pytest

from src.config import load_params, resolve


@pytest.fixture(scope="session")
def params():
    return load_params()


@pytest.fixture(scope="session")
def trained_model(params, tmp_path_factory):
    """Make sure a model exists before the tests that need one.

    Training the three candidates on ~450 rows takes a couple of seconds, so it
    is cheaper to just do it than to ship a fixture model in the repo. MLflow
    runs go to a temp dir so the test suite does not pollute ./mlruns.
    """
    os.environ.setdefault(
        "MLFLOW_TRACKING_URI", "file:" + str(tmp_path_factory.mktemp("mlruns"))
    )

    from src.data import make_dataset
    from src.models import train

    processed = resolve(params["data"]["processed_dir"])
    if not (processed / "train.csv").exists():
        make_dataset.main()

    model_path = resolve(params["paths"]["model_file"])
    if not model_path.exists():
        train.main()
    return model_path
