from pathlib import Path

import numpy as np

from irap.models.lstm import KerasLSTMRegressor, _safe_std
from irap.preprocessing.design import build_design


def test_safe_std_keeps_rare_flags_unscaled():
    X = np.column_stack([np.r_[np.zeros(999), 1.0], np.random.default_rng(0).normal(0, 0.008, 1000)])
    s = _safe_std(X)
    assert s[0] == 1.0 and 0.006 < s[1] < 0.01


def test_lstm_callbacks_checkpoint(tmp_path, co2_df, co2_spec):
    d = build_design(co2_df, co2_spec)
    tr = d.train_idx[-400:]
    ckpt = tmp_path / "best.keras"
    m = KerasLSTMRegressor(n_seq_features=d.n_seq_features, units=8, epochs=4, patience=2,
                           checkpoint_path=str(ckpt))
    m.fit(d.X_seq[tr], d.y[tr])
    assert Path(ckpt).exists()  # ModelCheckpoint wrote the best weights
    assert 1 <= m.best_epoch_ <= m.epochs_run_ <= 4
    pred = m.predict(d.X_seq[d.test_idx[:20]])
    assert pred.shape == (20,) and np.isfinite(pred).all()
