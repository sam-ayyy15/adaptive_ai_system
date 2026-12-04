"""Hyperparameter Tuning -> Grid Search with Cross-Validation (Fig. 2).

Every algorithm (including the Keras LSTM via its sklearn wrapper) is tuned by
GridSearchCV over the training split only. KFold is used for tabular data and
TimeSeriesSplit (with a purge gap) for temporal data. MSE selects the best configuration;
MAE and R² are recorded for every candidate.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV

from ..config import N_JOBS
from ..evaluation.metrics import SCORING
from ..models.repository import make_sklearn_estimator, param_grid
from ..preprocessing.design import Design


@dataclass
class TuneResult:
    algorithm: str
    estimator: object
    best_params: dict
    cv_best: dict
    cv_results: list[dict]
    n_candidates: int
    n_folds: int
    fit_seconds: float
    lstm: dict = field(default_factory=dict)


def _rows(cv_results: dict) -> list[dict]:
    rows = []
    for i, params in enumerate(cv_results["params"]):
        rows.append({
            "params": {k.replace("model__", ""): (v if v is None or isinstance(v, (int, float, str, bool)) else str(v))
                       for k, v in params.items()},
            "mse": float(-cv_results["mean_test_mse"][i]),
            "mse_std": float(cv_results["std_test_mse"][i]),
            "mae": float(-cv_results["mean_test_mae"][i]),
            "r2": float(cv_results["mean_test_r2"][i]),
            "rank": int(cv_results["rank_test_mse"][i]),
            "fit_time": float(cv_results["mean_fit_time"][i]),
        })
    return sorted(rows, key=lambda r: r["rank"])


def tune_and_fit(algorithm: str, design: Design, grid_size: str = "full", n_jobs: int = N_JOBS,
                 artifact_dir: Path | None = None) -> TuneResult:
    tr = design.train_idx
    y = design.y[tr]
    n_folds = design.cv.get_n_splits()
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        if algorithm == "lstm":
            from ..models.lstm import KerasLSTMRegressor

            if design.X_seq is None:
                raise ValueError("LSTM requires a time-series dataset")
            X = design.X_seq[tr]
            full = grid_size == "full"
            base = KerasLSTMRegressor(n_seq_features=design.n_seq_features, epochs=150 if full else 80,
                                      patience=12 if full else 8)
            grid = param_grid("lstm", grid_size, design.info.get("window"))
            gs = GridSearchCV(base, grid, scoring=SCORING, refit=False, cv=design.cv, n_jobs=1)
            gs.fit(X, y)
            best_i = int(np.argmin(gs.cv_results_["rank_test_mse"]))
            best_params = gs.cv_results_["params"][best_i]
            ckpt = str(artifact_dir / "lstm_checkpoint.keras") if artifact_dir else None
            final = clone(base).set_params(**best_params, checkpoint_path=ckpt)
            final.fit(X, y)
            lstm_info = {"history": final.history_, "best_epoch": final.best_epoch_, "epochs_run": final.epochs_run_,
                         "early_stopped": final.early_stopped_, "max_epochs": final.epochs,
                         "patience": final.patience, "checkpoint": ckpt}
        else:
            X = design.X_tab.iloc[tr]
            est = make_sklearn_estimator(algorithm, design.numeric, design.categorical, n_jobs=1)
            grid = param_grid(algorithm, grid_size)
            gs = GridSearchCV(est, grid, scoring=SCORING, refit="mse", cv=design.cv, n_jobs=n_jobs)
            gs.fit(X, y)
            best_i = int(gs.best_index_)
            best_params = gs.best_params_
            final = gs.best_estimator_
            lstm_info = {}
    rows = _rows(gs.cv_results_)
    best_row = next(r for r in rows if r["rank"] == 1)
    return TuneResult(
        algorithm=algorithm, estimator=final,
        best_params={k.replace("model__", ""): v for k, v in best_params.items()},
        cv_best={"mse": best_row["mse"], "mae": best_row["mae"], "r2": best_row["r2"]},
        cv_results=rows, n_candidates=len(rows), n_folds=n_folds, fit_seconds=time.time() - t0, lstm=lstm_info)


def predict(algorithm: str, estimator, design: Design, idx: np.ndarray) -> np.ndarray:
    if algorithm == "lstm":
        return estimator.predict(design.X_seq[idx])
    return estimator.predict(design.X_tab.iloc[idx])
