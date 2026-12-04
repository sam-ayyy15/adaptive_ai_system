"""Central configuration for the Intelligent Regression Analytics Pipeline (IRAP)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("IRAP_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
UPLOAD_DIR = DATA_DIR / "uploads"
ARTIFACTS_DIR = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
DB_PATH = Path(os.getenv("IRAP_DB", ARTIFACTS_DIR / "irap.db"))

for _d in (RAW_DIR, UPLOAD_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
# Parallel workers for GridSearchCV. Kept modest: the target machine has ~3 GB RAM.
N_JOBS = int(os.getenv("IRAP_N_JOBS", "4"))
# Threads TensorFlow may use for the LSTM (CPU only).
TF_THREADS = int(os.getenv("IRAP_TF_THREADS", "4"))

TEST_FRACTION = 0.2          # hold-out share (chronological for time series)
CV_FOLDS_TABULAR = 5         # KFold splits for GridSearchCV on tabular data
CV_FOLDS_TIMESERIES = 3      # TimeSeriesSplit splits for temporal data

# Meta-knowledge-base construction limits (memory / time budget)
KB_MAX_ROWS = int(os.getenv("IRAP_KB_MAX_ROWS", "5000"))
KB_MAX_FEATURES = 100
# Cap for any user run so a huge upload cannot exhaust RAM
RUN_MAX_ROWS = int(os.getenv("IRAP_RUN_MAX_ROWS", "50000"))

# Risk scoring: percentile of prediction within historical target distribution
RISK_BANDS = [
    (0.0, 50.0, "Low"),
    (50.0, 75.0, "Moderate"),
    (75.0, 90.0, "High"),
    (90.0, 100.0001, "Critical"),
]
INTERVAL_QUANTILES = (5, 95)  # residual percentiles for prediction intervals

ALGORITHMS = ["random_forest", "gradient_boosting", "linear_regression", "elastic_net", "lstm"]
ALGORITHM_LABELS = {
    "random_forest": "Random Forest Regressor",
    "gradient_boosting": "Gradient Boosting Regressor",
    "linear_regression": "Linear Regression",
    "elastic_net": "ElasticNet",
    "lstm": "LSTM",
}
ALGORITHM_FAMILY = {
    "random_forest": "ensemble",
    "gradient_boosting": "ensemble",
    "linear_regression": "linear",
    "elastic_net": "linear",
    "lstm": "deep_learning",
}

HTTP_HEADERS = {"User-Agent": "irap-research-pipeline/1.0"}
