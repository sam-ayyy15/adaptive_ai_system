import numpy as np

from irap.data.catalog import load_dataset
from irap.preprocessing.design import build_design, make_supervised


def test_tabular_design_diabetes():
    df, spec = load_dataset("diabetes")
    d = build_design(df, spec)
    assert d.task_type == "tabular"
    assert len(d.y) == 442
    assert set(d.train_idx).isdisjoint(d.test_idx)
    assert len(d.train_idx) + len(d.test_idx) == 442
    assert d.categorical == ["sex"]


def test_supervised_framing_has_no_leakage(co2_df, co2_spec):
    sup = make_supervised(co2_df, co2_spec)
    h = co2_spec.horizon
    y_series = co2_df.sort_values("week")["co2"].interpolate(limit=3).to_numpy()
    times = co2_df.sort_values("week")["week"].reset_index(drop=True)
    pos = {t: i for i, t in enumerate(times)}
    for k in range(0, len(sup["y"]), 97):
        i = pos[sup["origin_times"][k]]
        # lag-0 feature is the value at the origin; label is the value h steps later
        assert np.isclose(sup["X_tab"]["y_lag0"].iloc[k], y_series[i])
        assert np.isclose(sup["y"][k], y_series[i + h])
        # LSTM window ends at the origin (never includes the future)
        assert np.isclose(sup["X_seq"][k, -1, 0], y_series[i])


def test_chronological_split_with_purge_gap(co2_df, co2_spec):
    d = build_design(co2_df, co2_spec)
    h = co2_spec.horizon
    assert d.train_idx.max() + h <= d.test_idx.min()  # purge gap of h-1 samples
    assert d.cv.gap == h - 1
    for tr, va in d.cv.split(d.X_tab.iloc[d.train_idx]):
        assert tr.max() < va.min()
