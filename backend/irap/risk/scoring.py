"""Risk Scoring -> Percentile Calculation (Fig. 2).

A prediction is scored by its percentile within the historical (training) target distribution.
For example, a forecast ILI level at the 93rd percentile of past weeks is "Critical" healthcare demand.

Prediction intervals are level-conditional split-conformal intervals built from hold-out residuals.
Errors are much larger when the target is elevated (flu peaks, volatility spikes, expensive houses),
so one fixed-width band covers ~100% of calm cases but only ~55–75% of High/Critical ones, which is
exactly when the range matters. Residuals are therefore calibrated separately for "elevated"
forecasts (≥ 75th percentile, i.e. High/Critical) and "normal" ones.

The reported coverage is validated honestly by cross-fitting: calibrate on one half of the hold-out
period, measure coverage on the other half, and vice versa. It is never measured on the same
residuals that built the interval.
"""
from __future__ import annotations

import numpy as np

from ..config import INTERVAL_QUANTILES, RISK_BANDS

ELEVATED_PCT = 75.0   # forecasts at or above this percentile (High / Critical) get their own error distribution
MIN_GROUP = 30        # fewer calibration residuals than this -> pool with the global distribution


def reference_profile(y_hist) -> list[float]:
    """101 percentiles (0..100) of the historical target, stored with the model."""
    return [float(v) for v in np.percentile(np.asarray(y_hist, float), np.arange(101))]


def percentile_of(value: float, profile: list[float]) -> float:
    prof = np.asarray(profile, float)
    if value <= prof[0]:
        return 0.0
    if value >= prof[-1]:
        return 100.0
    # handle flat regions by averaging the percentile range that shares this value
    lo = np.searchsorted(prof, value, side="left")
    hi = np.searchsorted(prof, value, side="right")
    if hi > lo:
        return float((lo + hi - 1) / 2)
    return float(np.interp(value, prof, np.arange(101)))


def band(pct: float) -> str:
    for lo, hi, name in RISK_BANDS:
        if lo <= pct < hi:
            return name
    return RISK_BANDS[-1][2]


# ----------------------------------------------------------------------------- intervals
def _conformal(resid: np.ndarray) -> list[float]:
    """Finite-sample split-conformal quantiles of residuals (lower at q_lo, upper at q_hi)."""
    r = np.sort(np.asarray(resid, float))
    n = len(r)
    a_lo, a_hi = INTERVAL_QUANTILES[0] / 100, INTERVAL_QUANTILES[1] / 100
    k_lo = int(np.clip(np.floor(a_lo * (n + 1)) - 1, 0, n - 1))
    k_hi = int(np.clip(np.ceil(a_hi * (n + 1)) - 1, 0, n - 1))
    return [float(r[k_lo]), float(r[k_hi])]


def _group_quantiles(resid: np.ndarray, elevated: np.ndarray, min_group: int) -> dict:
    glob = _conformal(resid)
    out = {"global": glob}
    for name, m in (("elevated", elevated), ("normal", ~elevated)):
        pooled = int(m.sum()) < min_group
        out[name] = {"q": glob if pooled else _conformal(resid[m]), "n": int(m.sum()), "pooled": pooled}
    return out


def _covered(resid, q) -> np.ndarray:
    return (resid >= q[0]) & (resid <= q[1])


def calibrate_intervals(y_true, y_pred, profile: list[float]) -> dict:
    """Level-conditional conformal interval + honest cross-fitted coverage (see module docstring)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    resid = y_true - y_pred
    elevated = np.array([percentile_of(p, profile) >= ELEVATED_PCT for p in y_pred])
    groups = _group_quantiles(resid, elevated, MIN_GROUP)

    # cross-fit over the two (chronological) halves of the hold-out set
    n, h = len(resid), len(resid) // 2
    halves = [np.arange(n) < h, np.arange(n) >= h]
    cov = {"overall": [], "elevated": [], "normal": []}
    cov_fixed = {"overall": [], "elevated": [], "normal": []}
    for cal, ev in (halves, halves[::-1]):
        g = _group_quantiles(resid[cal], elevated[cal], MIN_GROUP // 2)
        for i in np.where(ev)[0]:
            grp = "elevated" if elevated[i] else "normal"
            hit = bool(_covered(resid[i], g[grp]["q"]))
            hit_fixed = bool(_covered(resid[i], g["global"]))
            for k in ("overall", grp):
                cov[k].append(hit)
                cov_fixed[k].append(hit_fixed)
    summ = lambda d: {k: (round(100 * float(np.mean(v)), 1) if v else None) for k, v in d.items()}
    return {
        "method": "level-conditional split conformal",
        "nominal": INTERVAL_QUANTILES[1] - INTERVAL_QUANTILES[0],
        "split_percentile": ELEVATED_PCT,
        "global": groups["global"], "elevated": groups["elevated"], "normal": groups["normal"],
        "validated_coverage": summ(cov),                  # what the reported interval actually achieves
        "validated_coverage_fixed_width": summ(cov_fixed),  # the old single-band method, for comparison
        "n_eval": {k: len(v) for k, v in cov.items()},
    }


def interval_for(prediction: float, pct: float, cal) -> dict | None:
    if not cal:
        return None
    if isinstance(cal, (list, tuple)):  # legacy models: one global residual band
        return {"low": float(prediction + cal[0]), "high": float(prediction + cal[1]),
                "coverage": INTERVAL_QUANTILES[1] - INTERVAL_QUANTILES[0], "group": "global", "validated_coverage": None}
    grp = "elevated" if pct >= cal["split_percentile"] else "normal"
    q = cal[grp]["q"]
    return {"low": float(prediction + q[0]), "high": float(prediction + q[1]), "coverage": cal["nominal"],
            "group": grp, "pooled": cal[grp]["pooled"], "calibration_n": cal[grp]["n"],
            "validated_coverage": cal["validated_coverage"].get(grp),
            "validated_coverage_overall": cal["validated_coverage"].get("overall"),
            "method": cal["method"]}


def score(prediction: float, profile: list[float], resid_cal=None) -> dict:
    pct = percentile_of(float(prediction), profile)
    out = {"prediction": float(prediction), "percentile": round(pct, 2), "risk_band": band(pct),
           "bands": [{"from": lo, "to": min(hi, 100.0), "label": name} for lo, hi, name in RISK_BANDS]}
    iv = interval_for(float(prediction), pct, resid_cal)
    if iv:
        out["interval"] = iv
    return out
