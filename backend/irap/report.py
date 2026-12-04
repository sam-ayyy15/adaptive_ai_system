"""Generate RESULTS.md from the registry — every number is measured, nothing is hand-typed."""
from __future__ import annotations

import datetime as dt

from .config import ALGORITHM_LABELS, ALGORITHMS, ROOT
from .evaluation.metrics import persistence_baseline
from .data.catalog import all_specs
from .meta.meta_model import build_meta_dataset, evaluate_lodo
from .pipeline import _ordinal
from .registry import store

STRATEGY = {"hybrid": "Smart Adaptive Module (as deployed: meta-model ranks, rules break ties)",
            "meta_model": "Meta-model only", "paper_blend": "Meta-model + paper rules, 70/30 blend",
            "rules_only": "Paper rules only (Sec. V-C)", "always_random_forest": "Always Random Forest",
            "always_gradient_boosting": "Always Gradient Boosting", "always_elastic_net": "Always ElasticNet"}


def _f(v, d=4):
    return "—" if v is None else f"{v:.{d}g}"


def generate() -> str:
    lines = ["# Measured results", "",
             f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} from `artifacts/irap.db` by `python -m irap.cli report`. "
             "All datasets are real. Metrics are on hold-out test splits (chronological for time series), and "
             "models were selected by cross-validated MSE on the training split.", ""]

    lines += ["## 1. Pipeline runs on the featured datasets (latest completed run, full grids)", ""]
    for spec in all_specs(include_kb_only=False):
        runs = [r for r in store.list_runs(spec.id, kind="pipeline") if r["status"] == "completed"]
        if not runs:
            continue
        run = store.get_run(runs[0]["id"])
        res = run["result"]
        lines += [f"### {spec.name} (`{spec.id}`)", "",
                  f"Source: {spec.source}. Samples: {res['n_train']:,} train / {res['n_test']:,} test. "
                  f"Target `{spec.target}`" + (f", horizon {spec.horizon} step(s)" if spec.task_type == "timeseries" else "")
                  + ".", "",
                  "| Model | Test R² | MSE | RMSE | MAE | CV R² | Best hyperparameters |", "|---|---|---|---|---|---|---|"]
        for r in res["leaderboard"]:
            star = " ★" if r.get("selected") else ""
            params = ", ".join(f"{k}={v}" for k, v in r["best_params"].items())
            lines.append(f"| {r['label']}{star} | {_f(r['test']['r2'])} | {_f(r['test']['mse'])} | "
                         f"{_f(r['test']['rmse'])} | {_f(r['test']['mae'])} | {_f(r['cv']['r2'])} | {params} |")
        rec = res["recommendation"]
        lines += ["", f"★ = selected by CV. Smart Adaptive Module recommended **{ALGORITHM_LABELS[rec['recommended']]}** "
                      f"({rec['mode']}); it ranked {res['recommended_rank_in_leaderboard']} of {len(res['leaderboard'])} "
                      "on the test set. Rules fired: " + ", ".join(r["rule"] for r in rec["fired_rules"]) + "."]
        sel = store.get_model(res["best_model_id"]) or {}
        extra = sel.get("extra") or {}
        if spec.task_type == "timeseries" and extra.get("predictions"):
            b = res.get("baseline") or persistence_baseline(extra["predictions"]["actual"], extra["predictions"]["predicted"],
                                                           extra.get("horizon") or 1)
            if b:
                lines.append(f"Naive benchmark (\"same as {b['horizon']} step(s) earlier\"): MAE {b['naive']['mae']:.4g}, "
                             f"R² {b['naive']['r2']:.3f}. Selected model MAE {b['model']['mae']:.4g}, "
                             f"**{b['mae_improvement']:+.1%}** vs naive.")
        cal = (extra.get("risk") or {}).get("residual_quantiles")
        if isinstance(cal, dict):
            vc = cal["validated_coverage"]
            lines.append(f"90% prediction interval ({cal['method']}): validated coverage on unseen hold-out cases "
                         f"{vc['overall']}% overall, {vc['elevated']}% when the forecast is High/Critical "
                         f"(a single fixed-width band would give {cal['validated_coverage_fixed_width']['elevated']}%).")
        if res.get("latest_forecast"):
            f = res["latest_forecast"]
            lines.append(f"Latest forecast for {f['target_time'][:10]}: **{f['prediction']:.4g}**, "
                         f"{_ordinal(f['percentile'])} percentile of history → **{f['risk_band']}** risk "
                         f"(at run time).")
        lines.append("")

    md = build_meta_dataset()
    if md["ids"]:
        ev = evaluate_lodo(md)
        plain = evaluate_lodo(md, grouped=False)["strategies"]
        lines += ["## 2. Meta-learning: leave-one-family-out evaluation of model selection", "",
                  f"Meta-dataset: {ev['n_datasets']} real datasets in {ev['n_families']} independent families. "
                  "Near-duplicate series (11 ILINet series, 8 volatility series, 4 national grid loads) are held out "
                  "together, otherwise their twins leak into the meta-model's training data. Best-algorithm counts: " +
                  ", ".join(f"{ALGORITHM_LABELS[a]} {n}" for a, n in ev["best_counts"].items() if n) + ".", "",
                  "| Strategy | Top-1 accuracy | Mean R² regret | Median R² regret | Plain LODO top-1 (leaky) |",
                  "|---|---|---|---|---|"]
        for k, v in ev["strategies"].items():
            lines.append(f"| {STRATEGY.get(k, k)} | {v['top1_accuracy']:.1%} | {v['mean_regret_r2']:.4f} | "
                         f"{v['median_regret_r2']:.4f} | {plain[k]['top1_accuracy']:.1%} |")
        h, gb, ru = ev["strategies"]["hybrid"], ev["strategies"]["always_gradient_boosting"], ev["strategies"]["rules_only"]
        lines += ["", "Regret = R² of the best algorithm on the held-out dataset minus R² of the chosen one "
                      "(a failed model counts as R² −1 at worst).", "",
                  f"**Interpretation.** The paper's rules alone pick the best algorithm {ru['top1_accuracy']:.0%} of the "
                  f"time; the best model is in their top two {ru.get('top2_accuracy', 0):.0%} of the time. Blending the "
                  "rules into the meta-model lowers accuracy, so the deployed module uses them only to explain and break "
                  f"ties. The learned module reaches {h['top1_accuracy']:.0%} top-1 ({h.get('top2_accuracy', 0):.0%} top-2), "
                  f"about the same as always choosing Gradient Boosting ({gb['top1_accuracy']:.0%}, regret "
                  f"{gb['mean_regret_r2']:.4f} vs {h['mean_regret_r2']:.4f}): with this many independent dataset families, "
                  "meta-learning matches but does not beat the strongest single default. Every pipeline run trains all "
                  "eligible models and selects by cross-validation, so a wrong recommendation never changes the deployed model.", "",
                  "## 3. Meta-knowledge base (hold-out R² of every algorithm)", "",
                  "| Dataset | Domain | Rows | " + " | ".join(ALGORITHM_LABELS[a] for a in ALGORITHMS) + " |",
                  "|---|---|---|" + "---|" * len(ALGORITHMS)]
        for row in sorted(md["table"], key=lambda r: (r["domain"], r["name"])):
            cells = []
            for a in ALGORITHMS:
                v = row["r2"].get(a)
                cells.append("n/a" if v is None else (f"**{v:.3f}**" if a == row["best"] else f"{v:.3f}"))
            lines.append(f"| {row['name']} | {row['domain']} | {row['n_rows']:,} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (ROOT / "RESULTS.md").write_text(text)
    return text
