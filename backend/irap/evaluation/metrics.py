"""Model Evaluation Metrics (Fig. 2): MSE, MAE, R² — plus RMSE (Sec. I-B)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SCORING = {"mse": "neg_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mse = float(mean_squared_error(y_true, y_pred))
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)), "n": int(len(y_true))}


def persistence_baseline(actual, predicted, horizon: int) -> dict | None:
    """Naive forecast y(t+h) = y(t), the benchmark any time-series model must beat.

    Test samples are consecutive forecast origins, so the value observed at the origin of sample i is the
    target of sample i-h. Both the naive forecast and the model are scored on the same samples (i >= h)."""
    a, f = np.asarray(actual, float), np.asarray(predicted, float)
    h = int(horizon or 1)
    if len(a) <= h + 2:
        return None
    naive, model = regression_metrics(a[h:], a[:-h]), regression_metrics(a[h:], f[h:])
    return {"naive": naive, "model": model, "horizon": h,
            "mae_improvement": 1 - model["mae"] / naive["mae"] if naive["mae"] > 0 else None,
            "rmse_improvement": 1 - model["rmse"] / naive["rmse"] if naive["rmse"] > 0 else None}
