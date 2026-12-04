"""Meta-dataset + Meta-model (Fig. 3).

The meta-dataset has one row per dataset in the meta-knowledge base: its meta-features and
the hold-out R² every regression algorithm achieved on it. The meta-model, a Random Forest
classifier, learns to map meta-features to the best-performing algorithm. Quality is
measured with leave-one-dataset-out (LODO) cross-validation against simple baselines.
"""
from __future__ import annotations

import datetime as dt
from collections import defaultdict

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from ..config import ALGORITHMS, ARTIFACTS_DIR, RANDOM_STATE
from ..registry import store
from .features import META_FEATURE_NAMES
from .rules import eligible_algorithms, rule_scores

META_MODEL_PATH = ARTIFACTS_DIR / "meta_model.joblib"
# Weight of the meta-model probability vs. the paper's rule score. Chosen from data: under leave-one-family-out
# evaluation on 61 real datasets every rule weight > 0 lowered accuracy and raised regret (alpha 0.7: 36% top-1,
# regret 0.037; alpha 1.0: 47.5%, 0.016). The rules therefore act only as explanation, tie-breaker and cold-start
# fallback (no meta-model yet). PAPER_ALPHA keeps the original 70/30 blend available for comparison.
HYBRID_ALPHA = 1.0
PAPER_ALPHA = 0.7
TIE_BREAK = 1e-3    # rules break exact ties between meta-model probabilities (granularity 1/300)
MIN_INSTANCES = 8
R2_FLOOR = -1.0  # a failed model counts as "much worse than predicting the mean", so one blow-up cannot dominate regret


def build_meta_dataset() -> dict:
    """Latest experiment per (dataset, algorithm) -> performance table + meta-feature matrix."""
    kb = {d["dataset_id"]: d for d in store.list_kb_datasets() if d["status"] == "done" and d["meta_features"]}
    perf: dict[str, dict[str, float]] = defaultdict(dict)
    for e in store.list_kb_experiments():  # ordered by id -> later experiments overwrite earlier
        if e["dataset_id"] in kb and e["test_r2"] is not None:
            perf[e["dataset_id"]][e["algorithm"]] = float(e["test_r2"])
    ids, X, best, table = [], [], [], []
    for did, d in kb.items():
        mf = d["meta_features"]
        elig = eligible_algorithms(mf)
        p = perf.get(did, {})
        if not all(a in p for a in elig):
            continue  # incomplete comparison -> cannot label the winner fairly
        winner = max(elig, key=lambda a: p[a])
        ids.append(did)
        X.append([mf.get(k, 0.0) for k in META_FEATURE_NAMES])
        best.append(winner)
        table.append({"dataset_id": did, "name": d["name"], "domain": d["domain"], "task_type": d["task_type"],
                      "n_rows": d["n_rows"], "best": winner, "r2": {a: p.get(a) for a in ALGORITHMS},
                      "meta_features": mf})
    return {"ids": ids, "X": np.asarray(X, float).reshape(-1, len(META_FEATURE_NAMES)), "best": best,
            "table": table}


def _fit(X: np.ndarray, y: list[str]) -> RandomForestClassifier:
    # no class re-weighting: with one LSTM win among 61 datasets, "balanced" weights over-predict rare classes
    clf = RandomForestClassifier(n_estimators=300, class_weight=None, min_samples_leaf=1,
                                 random_state=RANDOM_STATE, n_jobs=2)
    return clf.fit(X, y)


def _proba(clf, x: np.ndarray) -> dict[str, float]:
    p = clf.predict_proba(x.reshape(1, -1))[0]
    out = {a: 0.0 for a in ALGORITHMS}
    for cls, v in zip(clf.classes_, p):
        out[cls] = float(v)
    return out


def combine(proba: dict[str, float] | None, rules: dict[str, float], elig: list[str],
            alpha: float = HYBRID_ALPHA) -> dict[str, float]:
    if proba is None:
        return {a: (rules[a] if a in elig else 0.0) for a in ALGORITHMS}
    tot = sum(proba[a] for a in elig) or 1.0
    return {a: (alpha * proba[a] / tot + (1 - alpha) * rules[a] + TIE_BREAK * rules[a]) if a in elig else 0.0
            for a in ALGORITHMS}


def _pick(scores: dict[str, float], elig: list[str]) -> str:
    return max(elig, key=lambda a: (scores[a], -ALGORITHMS.index(a)))


def dataset_family(dataset_id: str) -> str:
    """Datasets derived from the same underlying series (e.g. 10 US regions of ILINet, 8 volatility series,
    4 national grid loads) are near-duplicates; they must be held out together or evaluation leaks."""
    if dataset_id.startswith("ilinet_"):
        return "ilinet"
    if dataset_id.endswith("_vol"):
        return "volatility"
    if dataset_id.startswith("grid_load_"):
        return "grid_load"
    return dataset_id


def evaluate_lodo(md: dict, grouped: bool = True) -> dict:
    """Leave-one-dataset-out evaluation of selection strategies (top-1 accuracy and R² regret).

    With grouped=True (default) the held-out dataset's whole family is removed from the meta-model's
    training data (leave-one-family-out), so near-duplicate series cannot inflate the score."""
    n = len(md["ids"])
    strategies = ["hybrid", "meta_model", "paper_blend", "rules_only", "always_random_forest",
                  "always_gradient_boosting", "always_elastic_net"]
    top2 = {s: [] for s in ("hybrid", "rules_only")}
    hits = {s: [] for s in strategies}
    regrets = {s: [] for s in strategies}
    per_dataset = []
    for i in range(n):
        fam = dataset_family(md["ids"][i])
        mask = np.array([(dataset_family(d) != fam) if grouped else (j != i) for j, d in enumerate(md["ids"])])
        y_tr = [b for j, b in enumerate(md["best"]) if mask[j]]
        row = md["table"][i]
        mf, r2 = row["meta_features"], row["r2"]
        elig = eligible_algorithms(mf)
        oracle = max(r2[a] for a in elig)
        rules, _ = rule_scores(mf)
        if len(set(y_tr)) > 1:
            clf = _fit(md["X"][mask], y_tr)
            proba = _proba(clf, md["X"][i])
        else:
            proba = {a: float(a == y_tr[0]) for a in ALGORITHMS}
        picks = {
            "meta_model": _pick(combine(proba, rules, elig, alpha=1.0), elig),
            "hybrid": _pick(combine(proba, rules, elig), elig),
            "paper_blend": _pick(combine(proba, rules, elig, alpha=PAPER_ALPHA), elig),
            "rules_only": _pick(combine(None, rules, elig), elig),
            "always_random_forest": "random_forest",
            "always_gradient_boosting": "gradient_boosting",
            "always_elastic_net": "elastic_net",
        }
        for s, sc in (("hybrid", combine(proba, rules, elig)), ("rules_only", combine(None, rules, elig))):
            ranked = sorted(elig, key=lambda a: (-sc[a], ALGORITHMS.index(a)))
            top2[s].append(row["best"] in ranked[:2])
        for s, a in picks.items():
            hits[s].append(a == row["best"])
            regrets[s].append(oracle - max(r2[a], R2_FLOOR))
        per_dataset.append({"dataset_id": row["dataset_id"], "name": row["name"], "best": row["best"],
                            "oracle_r2": oracle, "picks": picks})
    summary = {s: {"top1_accuracy": float(np.mean(hits[s])) if n else None,
                   "mean_regret_r2": float(np.mean(regrets[s])) if n else None,
                   "median_regret_r2": float(np.median(regrets[s])) if n else None} for s in strategies}
    for s in top2:
        summary[s]["top2_accuracy"] = float(np.mean(top2[s])) if n else None
    return {"n_datasets": n, "grouped": grouped, "n_families": len({dataset_family(d) for d in md["ids"]}),
            "strategies": summary, "per_dataset": per_dataset,
            "best_counts": {a: md["best"].count(a) for a in ALGORITHMS}}


def train_meta_model(evaluate: bool = True) -> dict | None:
    md = build_meta_dataset()
    n = len(md["ids"])
    if n < MIN_INSTANCES or len(set(md["best"])) < 2:
        return None
    clf = _fit(md["X"], md["best"])
    scaler = StandardScaler().fit(md["X"])
    evaluation = evaluate_lodo(md) if evaluate else {}
    if evaluate:
        evaluation["ungrouped_strategies"] = evaluate_lodo(md, grouped=False)["strategies"]
    importances = sorted(zip(META_FEATURE_NAMES, clf.feature_importances_.tolist()), key=lambda t: -t[1])
    evaluation["feature_importance"] = [{"feature": f, "importance": float(v)} for f, v in importances]
    bundle = {"model": clf, "scaler": scaler, "X": md["X"], "ids": md["ids"], "best": md["best"],
              "names": {r["dataset_id"]: r["name"] for r in md["table"]}, "features": META_FEATURE_NAMES,
              "n_instances": n, "trained_at": dt.datetime.now().isoformat(timespec="seconds"), "alpha": HYBRID_ALPHA}
    joblib.dump(bundle, META_MODEL_PATH)
    store.add_meta_model(n, evaluation, str(META_MODEL_PATH))
    _cache.clear()
    return evaluation


_cache: dict = {}


def load_meta_model() -> dict | None:
    if not META_MODEL_PATH.exists():
        return None
    mtime = META_MODEL_PATH.stat().st_mtime
    if _cache.get("mtime") != mtime:
        _cache.update({"mtime": mtime, "bundle": joblib.load(META_MODEL_PATH)})
    return _cache["bundle"]


def similar_datasets(bundle: dict, mf: dict, k: int = 3, exclude: str | None = None) -> list[dict]:
    x = bundle["scaler"].transform(np.asarray([[mf.get(f, 0.0) for f in bundle["features"]]]))[0]
    Z = bundle["scaler"].transform(bundle["X"])
    dist = np.sqrt(((Z - x) ** 2).sum(axis=1))
    out = []
    for j in np.argsort(dist):
        if bundle["ids"][j] == exclude:
            continue
        out.append({"dataset_id": bundle["ids"][j], "name": bundle["names"].get(bundle["ids"][j]),
                    "best_algorithm": bundle["best"][j], "distance": float(dist[j])})
        if len(out) == k:
            break
    return out
