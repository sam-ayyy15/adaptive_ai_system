"""Command-line interface.

    python -m irap.cli fetch [--all] [--refresh]
    python -m irap.cli kb build [--force] [--only ID ...]
    python -m irap.cli kb eval
    python -m irap.cli run DATASET [--algorithms all|auto|rf,gbr,...] [--grid full|kb] [--refresh]
    python -m irap.cli recommend DATASET
    python -m irap.cli report
    python -m irap.cli serve [--port 8000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _print_table(rows, cols):
    widths = [max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(cols, widths)))


def cmd_fetch(args):
    from .data.catalog import all_specs, load_dataset

    specs = all_specs(include_kb_only=args.all)
    for s in specs:
        try:
            df, _ = load_dataset(s.id, refresh=args.refresh)
            print(f"{s.id:22s} {df.shape[0]:>7,} rows × {df.shape[1]:>3} cols  ({s.source})")
        except Exception as e:
            print(f"{s.id:22s} FAILED: {e}")


def cmd_kb(args):
    from .meta.build_kb import build_knowledge_base
    from .meta.meta_model import build_meta_dataset, evaluate_lodo

    if args.action == "build":
        out = build_knowledge_base(args.only or None, force=args.force)
        print(f"done={len(out['processed'])} skipped={len(out['skipped'])} failed={len(out['failed'])}")
        ev = out["evaluation"]
    else:
        ev = evaluate_lodo(build_meta_dataset())
    if ev:
        print(f"\nMeta-dataset: {ev['n_datasets']} datasets; winners: {ev['best_counts']}")
        rows = [{"strategy": k, "top1_acc": f"{v['top1_accuracy']:.3f}", "mean_regret_R2": f"{v['mean_regret_r2']:.4f}",
                 "median_regret_R2": f"{v['median_regret_r2']:.4f}"} for k, v in ev["strategies"].items()]
        _print_table(rows, ["strategy", "top1_acc", "mean_regret_R2", "median_regret_R2"])


def cmd_run(args):
    from .pipeline import _ordinal, run_pipeline

    algos = args.algorithms
    if algos not in ("all", "auto"):
        algos = algos.split(",")
    res = run_pipeline(args.dataset, algorithms=algos, grid=args.grid, refresh=args.refresh, echo=print)
    print()
    rows = [{"model": r["label"] + (" *" if r.get("selected") else ""), "test_R2": f"{r['test']['r2']:.4f}", "MSE": f"{r['test']['mse']:.5g}",
             "RMSE": f"{r['test']['rmse']:.5g}", "MAE": f"{r['test']['mae']:.5g}", "cv_R2": f"{r['cv']['r2']:.4f}",
             "secs": f"{r['fit_seconds']:.0f}", "params": json.dumps(r["best_params"])} for r in res["leaderboard"]]
    _print_table(rows, ["model", "test_R2", "MSE", "RMSE", "MAE", "cv_R2", "secs", "params"])
    print("* = selected by lowest cross-validated MSE (test set used for reporting only)")
    print(f"Recommended: {res['recommendation']['recommended']} (rank {res['recommended_rank_in_leaderboard']} "
          f"in leaderboard) | {res['champion_decision']}")
    if res["latest_forecast"]:
        f = res["latest_forecast"]
        print(f"Forecast for {f['target_time'][:10]}: {f['prediction']:.4g} → {_ordinal(f['percentile'])} pct "
              f"({f['risk_band']}), 90% interval [{f['interval']['low']:.4g}, {f['interval']['high']:.4g}]")


def cmd_recommend(args):
    from .data.catalog import load_dataset
    from .meta.adaptive import recommend
    from .meta.features import extract_meta_features
    from .preprocessing.design import build_design

    df, spec = load_dataset(args.dataset)
    d = build_design(df, spec)
    rec = recommend(extract_meta_features(df, spec, d), args.dataset)
    print(rec["explanation"])
    _print_table(rec["ranking"], ["algorithm", "eligible", "score", "rule_score", "meta_probability"])


def cmd_recalibrate(args):
    from .risk.recalibrate import recalibrate_all

    print(f"recalibrated {recalibrate_all()} models")


def cmd_report(args):
    from .report import generate

    print(generate())


def cmd_serve(args):
    import uvicorn

    uvicorn.run("irap.api.main:app", host=args.host, port=args.port, reload=False)


def main(argv=None):
    p = argparse.ArgumentParser(prog="irap", description="Intelligent Regression Analytics Pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--all", action="store_true", help="include meta-knowledge-base-only datasets")
    f.add_argument("--refresh", action="store_true")
    f.set_defaults(func=cmd_fetch)
    k = sub.add_parser("kb")
    k.add_argument("action", choices=["build", "eval"])
    k.add_argument("--force", action="store_true")
    k.add_argument("--only", nargs="*")
    k.set_defaults(func=cmd_kb)
    r = sub.add_parser("run")
    r.add_argument("dataset")
    r.add_argument("--algorithms", default="all")
    r.add_argument("--grid", default="full", choices=["full", "kb"])
    r.add_argument("--refresh", action="store_true")
    r.set_defaults(func=cmd_run)
    rc = sub.add_parser("recommend")
    rc.add_argument("dataset")
    rc.set_defaults(func=cmd_recommend)
    rc = sub.add_parser("recalibrate", help="recompute risk intervals for trained models from stored hold-out predictions")
    rc.set_defaults(func=cmd_recalibrate)
    rp = sub.add_parser("report", help="write RESULTS.md from the registry")
    rp.set_defaults(func=cmd_report)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
