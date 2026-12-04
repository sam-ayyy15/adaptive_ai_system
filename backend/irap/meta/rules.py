"""Rule layer of the Smart Adaptive Module (paper Sec. V-C, implemented as stated).

* Datasets with more than 50% categorical features -> tree-based models (RF, GBR).
* Strongly correlated numerical features           -> Linear Regression / ElasticNet.
* Time-dependent datasets                          -> LSTM.
Plus two supporting rules from Sec. V-B: RF is robust to missing values, and ensembles are
the best general-purpose default when nothing else fires.
"""
from __future__ import annotations

from ..config import ALGORITHMS

CATEGORICAL_THRESHOLD = 0.5
TARGET_CORR_THRESHOLD = 0.5
FEATURE_CORR_THRESHOLD = 0.8
ACF_THRESHOLD = 0.5
LJUNGBOX_ALPHA = 0.05


def eligible_algorithms(mf: dict) -> list[str]:
    """LSTM needs an ordered sequence; all other models work on any dataset."""
    return [a for a in ALGORITHMS if a != "lstm" or mf.get("is_temporal", 0) >= 0.5]


def evaluate_rules(mf: dict) -> list[dict]:
    fired = []
    if mf["cat_ratio"] > CATEGORICAL_THRESHOLD:
        fired.append({"rule": "categorical_majority",
                      "condition": f"categorical feature ratio {mf['cat_ratio']:.0%} > 50%",
                      "recommends": {"random_forest": 1.0, "gradient_boosting": 1.0}})
    # For time series, lag features are trivially correlated; that signal belongs to the temporal rule.
    if mf["is_temporal"] < 0.5 and mf["cat_ratio"] <= CATEGORICAL_THRESHOLD and (
            mf["max_abs_target_corr"] >= TARGET_CORR_THRESHOLD or mf["max_abs_feat_corr"] >= FEATURE_CORR_THRESHOLD):
        fired.append({"rule": "strong_numeric_correlation",
                      "condition": (f"numeric-dominant data with max |corr(feature, target)| = "
                                    f"{mf['max_abs_target_corr']:.2f}, max |corr(feature, feature)| = "
                                    f"{mf['max_abs_feat_corr']:.2f}"),
                      "recommends": {"elastic_net": 1.0, "linear_regression": 0.9}})
    if mf["is_temporal"] >= 0.5 and (mf["ljungbox_p"] < LJUNGBOX_ALPHA or mf["target_acf1"] > ACF_THRESHOLD):
        fired.append({"rule": "temporal_dependency",
                      "condition": (f"time-indexed target with lag-1 autocorrelation {mf['target_acf1']:.2f}, "
                                    f"Ljung-Box p = {mf['ljungbox_p']:.3g}"),
                      "recommends": {"lstm": 1.0}})
    if mf["missing_cell_ratio"] > 0:
        fired.append({"rule": "missing_values",
                      "condition": f"{mf['missing_cell_ratio']:.1%} of cells missing",
                      "recommends": {"random_forest": 0.5}})
    if not fired:
        fired.append({"rule": "general_purpose_default",
                      "condition": "no specific characteristic detected",
                      "recommends": {"random_forest": 0.8, "gradient_boosting": 0.8}})
    return fired


def rule_scores(mf: dict) -> tuple[dict[str, float], list[dict]]:
    fired = evaluate_rules(mf)
    elig = eligible_algorithms(mf)
    scores = {a: 0.0 for a in ALGORITHMS}
    for r in fired:
        for a, w in r["recommends"].items():
            scores[a] += w
    top = max(scores[a] for a in elig) or 1.0
    return {a: (scores[a] / top if a in elig else 0.0) for a in ALGORITHMS}, fired
