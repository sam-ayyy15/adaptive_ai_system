"""Model repository (Fig. 2 "Model Types"): ensemble, linear and deep-learning regressors
with the hyperparameter grids searched by GridSearchCV.

Two grid sizes: "full" for user runs, "kb" (reduced) for building the meta-knowledge base.
"""
from __future__ import annotations

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.pipeline import Pipeline

from ..config import RANDOM_STATE
from ..preprocessing.build import make_preprocessor

GRIDS = {
    "full": {
        "random_forest": {"n_estimators": [100, 300], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 3]},
        "gradient_boosting": {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1], "max_depth": [2, 3, 5]},
        "linear_regression": {"fit_intercept": [True, False]},
        "elastic_net": {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0], "l1_ratio": [0.1, 0.5, 0.9]},
        "lstm": {"units": [32, 64], "lookback": ["half", "full"]},
    },
    "kb": {
        "random_forest": {"n_estimators": [100], "max_depth": [None, 12]},
        "gradient_boosting": {"n_estimators": [150], "learning_rate": [0.1], "max_depth": [3, 5]},
        "linear_regression": {"fit_intercept": [True]},
        "elastic_net": {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.5]},
        "lstm": {"units": [32], "lookback": ["full"]},
    },
}


def make_sklearn_estimator(algorithm: str, numeric: list[str], categorical: list[str], n_jobs: int = 1) -> Pipeline:
    if algorithm == "random_forest":
        model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=n_jobs)
    elif algorithm == "gradient_boosting":
        model = GradientBoostingRegressor(random_state=RANDOM_STATE)
    elif algorithm == "linear_regression":
        model = LinearRegression()
    elif algorithm == "elastic_net":
        model = ElasticNet(random_state=RANDOM_STATE, max_iter=20000)
    else:
        raise ValueError(f"Not an sklearn algorithm: {algorithm}")
    return Pipeline([("preprocess", make_preprocessor(numeric, categorical)), ("model", model)])


def param_grid(algorithm: str, size: str = "full", window: int | None = None) -> dict:
    grid = dict(GRIDS[size][algorithm])
    if algorithm == "lstm":
        w = int(window or 12)
        grid["lookback"] = sorted({max(4, w // 2) if v == "half" else w for v in grid["lookback"]})
        return grid
    return {f"model__{k}": v for k, v in grid.items()}
