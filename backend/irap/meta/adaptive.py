"""Smart Adaptive Module / Suggestion Engine (Fig. 2 and Fig. 3).

Turns a dataset's meta-features into a ranked list of regression algorithms ("Choose
Preferred Algorithm"). It combines
  * the meta-model trained on the meta-knowledge base (learned from real experiments): it ranks the algorithms;
  * the rule layer from the paper: it explains the data profile, breaks ties and is the cold-start fallback
    when no meta-model exists yet. Its weight in the ranking is set from data (see meta_model.HYBRID_ALPHA).
"""
from __future__ import annotations

from ..config import ALGORITHM_FAMILY, ALGORITHM_LABELS, ALGORITHMS
from .meta_model import HYBRID_ALPHA, _proba, combine, load_meta_model, similar_datasets
from .rules import eligible_algorithms, rule_scores


def recommend(mf: dict, dataset_id: str | None = None) -> dict:
    rules, fired = rule_scores(mf)
    elig = eligible_algorithms(mf)
    bundle = load_meta_model()
    proba = None
    if bundle is not None:
        import numpy as np

        x = np.asarray([mf.get(f, 0.0) for f in bundle["features"]], float)
        proba = _proba(bundle["model"], x)
    scores = combine(proba, rules, elig)
    ranking = sorted(ALGORITHMS, key=lambda a: (-(scores[a]), ALGORITHMS.index(a)))
    out_rank = [{
        "algorithm": a, "label": ALGORITHM_LABELS[a], "family": ALGORITHM_FAMILY[a], "eligible": a in elig,
        "score": round(scores[a], 4), "rule_score": round(rules[a], 4),
        "meta_probability": round(proba[a], 4) if proba else None,
    } for a in ranking]
    top = next(r for r in out_rank if r["eligible"])
    mode = "hybrid" if proba else "rules_only"
    reason = "; ".join(f"{r['condition']} → {', '.join(ALGORITHM_LABELS[k] for k in r['recommends'])}"
                       for r in fired)
    rule_top = max(elig, key=lambda a: (rules[a], -ALGORITHMS.index(a)))
    if proba:
        explanation = (f"Recommended {top['label']}: the meta-model (trained on {bundle['n_instances']} real datasets) "
                       f"gives it a {proba[top['algorithm']]:.0%} probability of being the best algorithm for data with "
                       f"this profile. Paper rules fired: {reason}.")
        if rule_top != top["algorithm"]:
            explanation += (f" The rules alone would suggest {ALGORITHM_LABELS[rule_top]}; they are used as explanation "
                            f"and tie-breaker because, in evaluation on real datasets, following them lowered accuracy.")
    else:
        explanation = f"Recommended {top['label']}. Rules fired: {reason}. No meta-model trained yet: using the rule layer only."
    return {
        "recommended": top["algorithm"], "ranking": out_rank, "fired_rules": fired, "mode": mode,
        "alpha": HYBRID_ALPHA if proba else 0.0, "explanation": explanation,
        "meta_model": {"n_instances": bundle["n_instances"], "trained_at": bundle["trained_at"]} if bundle else None,
        "similar_datasets": similar_datasets(bundle, mf, exclude=dataset_id) if bundle else [],
    }
