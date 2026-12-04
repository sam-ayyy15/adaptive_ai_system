"""LSTM regressor (TensorFlow/Keras) with the deep-learning callbacks of Fig. 2:
EarlyStopping and ModelCheckpoint. Wrapped as a scikit-learn estimator so that the same
GridSearchCV + cross-validation machinery tunes it.

Input: 3-D array (samples, window, channels). The first `n_seq_features` channels are the
time-varying sequence (target history + exogenous variables); remaining channels hold
target-time calendar features (constant over the window) and enter a dense side branch.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from ..config import RANDOM_STATE, TF_THREADS

_TF_READY = False
CLIP = 8.0


def _safe_std(X: np.ndarray) -> np.ndarray:
    """Per-channel std of a 2-D array; near-constant channels (>=98% one value, e.g. a weekend flag
    on trading-day data) are not rescaled, so a rare value cannot become a ~1e6 input."""
    std = X.std(0)
    med = np.median(X, axis=0)
    dominant = np.isclose(X, med, rtol=0, atol=1e-9).mean(0)
    return np.where((std < 1e-8) | (dominant >= 0.98), 1.0, std).astype(np.float32)


def _keras():
    global _TF_READY
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import tensorflow as tf
    import keras

    if not _TF_READY:
        tf.get_logger().setLevel("ERROR")  # silence benign tf.function retracing warnings
        try:
            tf.config.threading.set_intra_op_parallelism_threads(TF_THREADS)
            tf.config.threading.set_inter_op_parallelism_threads(2)
        except RuntimeError:
            pass  # already initialised
        _TF_READY = True
    return keras


class KerasLSTMRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, n_seq_features: int = 1, units: int = 32, lookback: int | None = None,
                 dropout: float = 0.1, learning_rate: float = 1e-3, epochs: int = 150, batch_size: int = 32,
                 patience: int = 12, validation_fraction: float = 0.15, checkpoint_path: str | None = None,
                 random_state: int = RANDOM_STATE, verbose: int = 0):
        self.n_seq_features = n_seq_features
        self.units = units
        self.lookback = lookback
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.checkpoint_path = checkpoint_path
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ helpers
    def _split(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        lb = int(self.lookback or X.shape[1])
        seq = X[:, -lb:, : self.n_seq_features]
        static = X[:, -1, self.n_seq_features:]
        return seq, static

    def _scale(self, seq, static):
        # Clip standardized inputs so a rare out-of-range value cannot blow up the recurrent state.
        seq = np.clip((seq - self.seq_mean_) / self.seq_std_, -CLIP, CLIP)
        if static.shape[1]:
            static = np.clip((static - self.static_mean_) / self.static_std_, -CLIP, CLIP)
        return [seq, static] if static.shape[1] else seq

    def _build(self, lookback: int, n_static: int):
        keras = _keras()
        seq_in = keras.Input(shape=(lookback, self.n_seq_features), name="sequence")
        x = keras.layers.LSTM(self.units, dropout=self.dropout, name="lstm")(seq_in)
        inputs = [seq_in]
        if n_static:
            st_in = keras.Input(shape=(n_static,), name="calendar")
            inputs.append(st_in)
            x = keras.layers.Concatenate()([x, st_in])
        x = keras.layers.Dense(32, activation="relu")(x)
        out = keras.layers.Dense(1, name="forecast")(x)
        model = keras.Model(inputs if len(inputs) > 1 else seq_in, out)
        model.compile(optimizer=keras.optimizers.Adam(self.learning_rate), loss="mse")
        return model

    # ------------------------------------------------------------------ sklearn API
    def fit(self, X, y):
        keras = _keras()
        keras.utils.set_random_seed(self.random_state)
        seq, static = self._split(X)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        # Standardization (fit on training data only)
        flat = seq.reshape(-1, seq.shape[2])
        self.seq_mean_, self.seq_std_ = flat.mean(0), _safe_std(flat)
        self.static_mean_ = static.mean(0) if static.shape[1] else np.zeros(0, np.float32)
        self.static_std_ = _safe_std(static) if static.shape[1] else np.ones(0, np.float32)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() + 1e-6)
        Xs, ys = self._scale(seq, static), (y - self.y_mean_) / self.y_std_

        n_val = max(1, int(len(y) * self.validation_fraction))  # chronological validation tail
        cut = len(y) - n_val
        tr = [a[:cut] for a in Xs] if isinstance(Xs, list) else Xs[:cut]
        va = [a[cut:] for a in Xs] if isinstance(Xs, list) else Xs[cut:]

        tmpdir = None if self.checkpoint_path else tempfile.mkdtemp(prefix="irap_lstm_")
        ckpt = self.checkpoint_path or os.path.join(tmpdir, "best.keras")
        Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True),
        ]
        self.model_ = self._build(seq.shape[1], static.shape[1])
        hist = self.model_.fit(tr, ys[:cut], validation_data=(va, ys[cut:]), epochs=self.epochs,
                               batch_size=self.batch_size, callbacks=callbacks, verbose=self.verbose, shuffle=True)
        loss, val = hist.history["loss"], hist.history["val_loss"]
        self.history_ = {"loss": [float(v) for v in loss], "val_loss": [float(v) for v in val]}
        self.best_epoch_ = int(np.argmin(val)) + 1
        self.epochs_run_ = len(loss)
        self.early_stopped_ = self.epochs_run_ < self.epochs
        self.checkpoint_file_ = ckpt
        if tmpdir:  # CV-fold checkpoints are transient; the final model's checkpoint is kept
            shutil.rmtree(tmpdir, ignore_errors=True)
            self.checkpoint_file_ = None
        return self

    def predict(self, X):
        if getattr(self, "model_", None) is None:
            self.model_ = _keras().models.load_model(self.checkpoint_file_)
        seq, static = self._split(X)
        pred = self.model_.predict(self._scale(seq, static), verbose=0, batch_size=256).reshape(-1)
        return pred * self.y_std_ + self.y_mean_

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "lstm_model.keras"
        self.model_.save(path)
        self.checkpoint_file_ = str(path)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["model_"] = None  # keras model is saved separately as .keras
        return state
