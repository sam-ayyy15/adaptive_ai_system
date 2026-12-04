"""Meta-feature extraction ("Calculate Meta-features", Fig. 3).

Characterises a dataset along the axes the paper names in Sec. V-C: distribution of feature
types, missing data, correlation / collinearity, and temporal dependency. Simple statistical
and landmarking meta-features (Pfahringer et al., 2000) are added so the meta-model can
learn more than the hand-written rules.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

from ..config import RANDOM_STATE
from ..preprocessing.build import make_preprocessor
from ..preprocessing.design import Design

META_FEATURE_NAMES = [
    "log_n_rows", "n_raw_features", "log_n_design_features", "dim_ratio",
    "cat_ratio", "num_ratio", "missing_cell_ratio", "missing_row_ratio",
    "mean_abs_feat_corr", "max_abs_feat_corr", "high_corr_pair_ratio",
    "mean_abs_target_corr", "max_abs_target_corr",
    "target_skew", "target_kurtosis", "target_cv", "mean_abs_feature_skew",
    "landmark_linear_r2", "landmark_tree_r2", "linear_minus_tree",
    "is_temporal", "target_acf1", "target_acf_max", "ljungbox_p",
]

_SAMPLE = 2000


def _safe(x, default=0.0) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    return default if not np.isfinite(x) else x


def _corr_stats(X: pd.DataFrame, y: np.ndarray) -> dict:
    num = X.select_dtypes(include=[np.number])
    num = num.loc[:, num.nunique() > 1]
    out = {"mean_abs_feat_corr": 0.0, "max_abs_feat_corr": 0.0, "high_corr_pair_ratio": 0.0,
           "mean_abs_target_corr": 0.0, "max_abs_target_corr": 0.0, "mean_abs_feature_skew": 0.0}
    if num.shape[1] == 0:
        return out
    if num.shape[1] > 60:  # keep the most target-correlated columns for tractability
        tc = num.apply(lambda c: abs(np.corrcoef(c.fillna(c.median()), y)[0, 1]))
        num = num[tc.sort_values(ascending=False).index[:60]]
    filled = num.fillna(num.median())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tcorr = filled.apply(lambda c: np.corrcoef(c, y)[0, 1]).abs().fillna(0.0)
        out["mean_abs_target_corr"] = _safe(tcorr.mean())
        out["max_abs_target_corr"] = _safe(tcorr.max())
        out["mean_abs_feature_skew"] = _safe(filled.apply(lambda c: abs(stats.skew(c))).mean())
        if filled.shape[1] > 1:
            cm = np.abs(np.corrcoef(filled.to_numpy().T))
            iu = np.triu_indices_from(cm, k=1)
            pairs = np.nan_to_num(cm[iu])
            out["mean_abs_feat_corr"] = _safe(pairs.mean())
            out["max_abs_feat_corr"] = _safe(pairs.max())
            out["high_corr_pair_ratio"] = _safe((pairs > 0.8).mean())
    return out


def _landmarkers(design: Design) -> dict:
    tr = design.train_idx
    if len(tr) > _SAMPLE:
        tr = tr[-_SAMPLE:] if design.is_temporal else np.random.default_rng(RANDOM_STATE).choice(tr, _SAMPLE, False)
        tr = np.sort(tr)
    X, y = design.X_tab.iloc[tr], design.y[tr]
    cv = design.cv if design.is_temporal else 3
    res = {}
    for name, est in [("landmark_linear_r2", RidgeCV(alphas=np.logspace(-3, 3, 13))),
                      ("landmark_tree_r2", DecisionTreeRegressor(max_depth=4, random_state=RANDOM_STATE))]:
        pipe = make_pipeline(make_preprocessor(design.numeric, design.categorical), est)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                score = cross_val_score(pipe, X, y, cv=cv, scoring="r2", n_jobs=1).mean()
        except Exception:
            score = 0.0
        res[name] = float(np.clip(_safe(score), -1.0, 1.0))
    res["linear_minus_tree"] = res["landmark_linear_r2"] - res["landmark_tree_r2"]
    return res


def _temporal(design: Design) -> dict:
    out = {"is_temporal": 0.0, "target_acf1": 0.0, "target_acf_max": 0.0, "ljungbox_p": 1.0}
    if not design.is_temporal:
        return out
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import acf

    series = design.info["history"]["value"].dropna().to_numpy()
    if len(series) < 20:
        return out
    nlags = int(min(max(10, design.info.get("window", 10)), len(series) // 3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = acf(series, nlags=nlags, fft=True)
        lb = acorr_ljungbox(series, lags=[min(10, nlags)], return_df=True)
    out.update({"is_temporal": 1.0, "target_acf1": _safe(a[1]), "target_acf_max": _safe(np.max(np.abs(a[2:]))),
                "ljungbox_p": _safe(lb["lb_pvalue"].iloc[0], 1.0)})
    return out


def extract_meta_features(raw_df: pd.DataFrame, spec, design: Design) -> dict:
    """Compute the meta-feature vector for a dataset (raw frame + model-ready design)."""
    cols = design.columns
    raw_feats = [c for c in raw_df.columns if c not in (spec.target, spec.time_col)]
    n_cat = len(cols.get("categorical", []))
    n_num = len(cols.get("numeric", [])) if not design.is_temporal else len(
        [c for c in raw_feats if pd.api.types.is_numeric_dtype(raw_df[c])])
    n_typed = max(1, n_cat + n_num)
    raw = raw_df[raw_feats] if raw_feats else pd.DataFrame(index=raw_df.index)
    y_train = design.y[design.train_idx]

    mf = {
        "log_n_rows": float(np.log10(max(len(design.y), 1))),
        "n_raw_features": float(len(raw_feats)),
        "log_n_design_features": float(np.log10(max(design.X_tab.shape[1], 1))),
        "dim_ratio": float(design.X_tab.shape[1] / max(len(design.y), 1)),
        "cat_ratio": float(n_cat / n_typed) if raw_feats else 0.0,
        "num_ratio": float(n_num / n_typed) if raw_feats else 1.0,
        "missing_cell_ratio": _safe(raw.isna().to_numpy().mean()) if raw.shape[1] else 0.0,
        "missing_row_ratio": _safe(raw.isna().any(axis=1).mean()) if raw.shape[1] else 0.0,
        "target_skew": _safe(stats.skew(y_train)),
        "target_kurtosis": _safe(stats.kurtosis(y_train)),
        "target_cv": _safe(np.std(y_train) / (abs(np.mean(y_train)) + 1e-9)),
    }
    mf["target_cv"] = float(np.clip(mf["target_cv"], 0, 100))
    sample = design.train_idx
    if len(sample) > _SAMPLE:
        sample = np.random.default_rng(RANDOM_STATE).choice(sample, _SAMPLE, replace=False)
    mf.update(_corr_stats(design.X_tab.iloc[sample], design.y[sample]))
    mf.update(_landmarkers(design))
    mf.update(_temporal(design))
    return {k: float(mf.get(k, 0.0)) for k in META_FEATURE_NAMES}
