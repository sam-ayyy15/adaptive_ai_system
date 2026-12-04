"""Pipeline orchestrator — executes the architecture of Fig. 2 end to end:

Data Preprocessing -> Meta Features -> Smart Adaptive Module (choose preferred algorithm)
-> Standardization -> Model training + Hyperparameter Tuning (GridSearchCV, DL callbacks)
-> Model Evaluation Metrics -> Risk Scoring (percentiles) -> Persistence/versioning
-> Historical Analysis & Evaluation (feeds back into the meta-knowledge base).
"""
from __future__ import annotations

import hashlib
import time
import traceback
import uuid
from typing import Callable

import numpy as np
import pandas as pd

from .config import ALGORITHM_LABELS, RUN_MAX_ROWS
from .data.catalog import load_dataset
from .evaluation.metrics import persistence_baseline, regression_metrics
from .history.analysis import drift_check, feed_knowledge_base
from .meta.adaptive import recommend
from .meta.features import extract_meta_features
from .meta.rules import eligible_algorithms
from .preprocessing.design import build_design
from .registry import artifacts, store
from .risk import scoring
from .tuning.grid import predict, tune_and_fit

STAGES = [
    ("preprocessing", "Data Preprocessing"),
    ("meta_features", "Meta Features"),
    ("adaptive_selection", "Smart Adaptive Module"),
    ("standardization", "Standardization"),
    ("tuning", "Model Training + Grid Search CV"),
    ("evaluation", "Model Evaluation Metrics"),
    ("risk_scoring", "Risk Scoring (Percentiles)"),
    ("persistence", "Model Persistence & Versioning"),
    ("historical_analysis", "Historical Analysis & Evaluation"),
]
MAX_POINTS = 1500


class Reporter:
    def __init__(self, run_id: str | None, echo: Callable[[str], None] | None = None):
        self.run_id, self.echo = run_id, echo
        self.stages = {k: {"label": lbl, "status": "pending"} for k, lbl in STAGES}

    def stage(self, key: str, status: str, detail: str | None = None, progress: float | None = None):
        st = self.stages[key]
        st["status"] = status
        st["started_at" if status == "running" else "finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        if detail:
            st["detail"] = detail
        msg = f"[{st['label']}] {detail or status}"
        if self.echo:
            self.echo(msg)
        if self.run_id:
            fields = {"stages": self.stages, "stage": key, "message": msg}
            if progress is not None:
                fields["progress"] = round(progress, 3)
            store.update_run(self.run_id, **fields)

    def message(self, msg: str, progress: float | None = None):
        if self.echo:
            self.echo(msg)
        if self.run_id:
            store.update_run(self.run_id, message=msg, **({"progress": round(progress, 3)} if progress else {}))


def _ordinal(p: float) -> str:
    n = int(round(p))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _data_hash(df: pd.DataFrame) -> str:
    return hashlib.sha1(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()[:16]


def _sample(arr, n=MAX_POINTS):
    return arr[-n:] if len(arr) > n else arr


def _model_insight(algorithm: str, estimator, design) -> list[dict]:
    """Top feature importances (trees) or standardized coefficients (linear models)."""
    if algorithm == "lstm":
        return []
    try:
        names = estimator[:-1].get_feature_names_out()
        model = estimator[-1]
        if hasattr(model, "feature_importances_"):
            vals, kind = model.feature_importances_, "importance"
        else:
            vals, kind = np.ravel(model.coef_), "coefficient"
        order = np.argsort(-np.abs(vals))[:20]
        return [{"feature": str(names[i]), "value": float(vals[i]), "kind": kind} for i in order]
    except Exception:
        return []


def resolve_algorithms(requested, recommendation: dict, mf: dict) -> list[str]:
    elig = eligible_algorithms(mf)
    if requested in (None, "all", ["all"]):
        return elig
    if requested in ("auto", ["auto"]):
        return [r["algorithm"] for r in recommendation["ranking"] if r["eligible"]][:2]
    if isinstance(requested, str):
        requested = [requested]
    chosen = [a for a in requested if a in elig]
    if not chosen:
        raise ValueError(f"None of {requested} is applicable; eligible: {elig}")
    return chosen


def run_pipeline(dataset_id: str, algorithms="all", grid: str = "full", refresh: bool = False,
                 run_id: str | None = None, echo: Callable[[str], None] | None = None) -> dict:
    run_id = run_id or uuid.uuid4().hex[:12]
    store.init_db()
    if store.get_run(run_id) is None:
        store.create_run(run_id, dataset_id, {"algorithms": algorithms, "grid": grid, "refresh": refresh})
    store.update_run(run_id, status="running", started_at=store.now())
    rep = Reporter(run_id, echo)
    t_start = time.time()
    try:
        # 1. Data preprocessing -----------------------------------------------------------
        rep.stage("preprocessing", "running", "loading real data", 0.02)
        df, spec = load_dataset(dataset_id, refresh=refresh)
        design = build_design(df, spec, max_rows=RUN_MAX_ROWS)
        dropped = design.columns.get("dropped", {})
        rep.stage("preprocessing", "done",
                  f"{len(df):,} rows → {len(design.y):,} samples, {design.X_tab.shape[1]} features "
                  f"({len(design.numeric)} numeric, {len(design.categorical)} categorical"
                  f"{', ' + str(len(dropped)) + ' dropped' if dropped else ''}); "
                  f"{'chronological' if design.is_temporal else 'random'} split "
                  f"{len(design.train_idx)}/{len(design.test_idx)}", 0.08)

        # 2. Meta features ----------------------------------------------------------------
        rep.stage("meta_features", "running", "profiling dataset characteristics")
        mf = extract_meta_features(df, spec, design)
        rep.stage("meta_features", "done", f"{len(mf)} meta-features computed", 0.12)

        # 3. Smart adaptive module --------------------------------------------------------
        rep.stage("adaptive_selection", "running")
        rec = recommend(mf, dataset_id)
        algos = resolve_algorithms(algorithms, rec, mf)
        rep.stage("adaptive_selection", "done",
                  f"recommended {ALGORITHM_LABELS[rec['recommended']]} ({rec['mode']}); training "
                  f"{', '.join(ALGORITHM_LABELS[a] for a in algos)}", 0.15)

        # 4. Standardization (inside every model pipeline, fit on training folds only) ------
        rep.stage("standardization", "done",
                  "StandardScaler (+ median imputation, one-hot encoding) fitted inside each CV fold; "
                  "LSTM inputs/targets standardized on training windows", 0.17)

        # 5. Training + grid search CV ----------------------------------------------------
        rep.stage("tuning", "running")
        results = {}
        model_ids = {a: f"{dataset_id}__{a}__{run_id}" for a in algos}
        for i, a in enumerate(algos):
            rep.message(f"Grid search for {ALGORITHM_LABELS[a]} ({i + 1}/{len(algos)})",
                        0.17 + 0.6 * i / len(algos))
            results[a] = tune_and_fit(a, design, grid_size=grid,
                                      artifact_dir=artifacts.model_dir(model_ids[a]) if a == "lstm" else None)
            r = results[a]
            rep.message(f"{ALGORITHM_LABELS[a]}: best CV R² {r.cv_best['r2']:.3f} over {r.n_candidates} "
                        f"configs × {r.n_folds} folds ({r.fit_seconds:.0f}s)", 0.17 + 0.6 * (i + 1) / len(algos))
        lstm_note = ""
        if "lstm" in results:
            li = results["lstm"].lstm
            lstm_note = (f"; LSTM early-stopped at epoch {li['epochs_run']} (best {li['best_epoch']}), "
                         f"checkpoint saved")
        rep.stage("tuning", "done", f"{sum(r.n_candidates for r in results.values())} configurations "
                                    f"evaluated{lstm_note}", 0.78)

        # 6. Evaluation -------------------------------------------------------------------
        rep.stage("evaluation", "running")
        te, tr = design.test_idx, design.train_idx
        y_test = design.y[te]
        preds, leaderboard = {}, []
        for a, r in results.items():
            preds[a] = predict(a, r.estimator, design, te)
            leaderboard.append({"algorithm": a, "label": ALGORITHM_LABELS[a], "model_id": model_ids[a],
                                "best_params": r.best_params, "cv": r.cv_best,
                                "test": regression_metrics(y_test, preds[a]), "fit_seconds": r.fit_seconds,
                                "n_candidates": r.n_candidates, "n_folds": r.n_folds})
        leaderboard.sort(key=lambda row: row["test"]["mse"])
        # Model selection uses cross-validated MSE on the training data only; the hold-out test
        # metrics are reported but never used to choose, so they stay an unbiased estimate.
        best = min(leaderboard, key=lambda row: row["cv"]["mse"])
        for row in leaderboard:
            row["selected"] = row is best
        rep.stage("evaluation", "done", f"selected (lowest CV MSE): {best['label']} — test R² "
                                        f"{best['test']['r2']:.3f}, MAE {best['test']['mae']:.4g}, "
                                        f"MSE {best['test']['mse']:.4g}", 0.82)

        # 7. Risk scoring ---------------------------------------------------------------------
        rep.stage("risk_scoring", "running")
        profile = scoring.reference_profile(design.y[tr])
        ref_period = None
        if design.is_temporal:
            ref_period = [str(design.target_times.iloc[tr[0]])[:10], str(design.target_times.iloc[tr[-1]])[:10]]
        risk_info = {}
        for a in results:
            risk_info[a] = {"profile": profile, "reference_period": ref_period,
                            "residual_quantiles": scoring.calibrate_intervals(y_test, preds[a], profile)}
        latest_risk = None
        if design.is_temporal:
            bm = results[best["algorithm"]].estimator
            Xl = design.latest["X_seq"] if best["algorithm"] == "lstm" else design.latest["X_tab"]
            fc = float(np.ravel(bm.predict(Xl))[0])
            latest_risk = {**scoring.score(fc, profile, risk_info[best["algorithm"]]["residual_quantiles"]),
                           "target_time": str(design.latest["target_time"]),
                           "origin_time": str(design.latest["origin_time"])}
        rep.stage("risk_scoring", "done",
                  (f"next forecast {latest_risk['prediction']:.4g} for {latest_risk['target_time'][:10]} → "
                   f"{_ordinal(latest_risk['percentile'])} percentile ({latest_risk['risk_band']})")
                  if latest_risk else "percentile reference distribution + residual intervals stored", 0.86)

        # 8. Persistence ------------------------------------------------------------------------
        rep.stage("persistence", "running")
        dhash = _data_hash(df)
        times = design.target_times
        for row in leaderboard:
            a = row["algorithm"]
            r = results[a]
            version = store.next_version(dataset_id, a)
            x_axis = ([str(t)[:19] for t in times.iloc[te]] if times is not None else [int(i) for i in te])
            extra = {
                "label": ALGORITHM_LABELS[a], "grid": grid, "task_type": design.task_type,
                "cv_results": r.cv_results[:30], "n_candidates": r.n_candidates, "n_folds": r.n_folds,
                "lstm": r.lstm, "risk": risk_info[a], "insight": _model_insight(a, r.estimator, design),
                "predictions": {"x": _sample(x_axis), "actual": _sample(y_test.tolist()),
                                "predicted": _sample(preds[a].tolist())},
                "target": spec.target, "horizon": spec.horizon, "schema": design.schema,
            }
            bundle = {"algorithm": a, "estimator": r.estimator, "task_type": design.task_type,
                      "dataset_id": dataset_id, "target": spec.target, "numeric": design.numeric,
                      "categorical": design.categorical, "feature_columns": list(design.X_tab.columns),
                      "schema": design.schema, "risk": risk_info[a], "spec": spec.public()}
            explain = None
            if a == "random_forest":
                n_ex = min(200, len(te))
                explain = {"X": design.X_tab.iloc[te[:n_ex]].reset_index(drop=True), "y": y_test[:n_ex],
                           "x_axis": x_axis[:n_ex]}
            adir = artifacts.save_model(model_ids[a], bundle, explain)
            store.add_model({"id": model_ids[a], "run_id": run_id, "dataset_id": dataset_id, "algorithm": a,
                             "version": version, "params": r.best_params, "cv": r.cv_best, "test": row["test"],
                             "fit_seconds": r.fit_seconds, "artifact_dir": str(adir), "is_champion": 0,
                             "data_hash": dhash, "extra": extra, "created_at": store.now()})
            row["version"] = version
        champ = store.get_champion(dataset_id)
        if champ is None or champ["data_hash"] != dhash or best["cv"]["mse"] <= champ["cv"]["mse"]:
            store.set_champion(best["model_id"])
            champion_decision = (f"{best['label']} v{best['version']} promoted to champion"
                                 + (f" (replacing {champ['id']})" if champ else ""))
        else:
            champion_decision = (f"existing champion {champ['id']} kept (CV MSE {champ['cv']['mse']:.4g} "
                                 f"< challenger {best['cv']['mse']:.4g} on identical data)")
        rep.stage("persistence", "done", champion_decision, 0.92)

        # 9. Historical analysis & feedback ---------------------------------------------------
        rep.stage("historical_analysis", "running")
        drift = drift_check(dataset_id, run_id)
        kb_note = ""
        if set(algos) == set(eligible_algorithms(mf)):
            feed_knowledge_base(dataset_id, spec, mf, len(design.y), run_id, leaderboard)
            from .meta.meta_model import load_meta_model, train_meta_model

            if load_meta_model() is not None:
                train_meta_model(evaluate=False)
                kb_note = "; results added to meta-knowledge base and meta-model retrained"
            else:
                kb_note = "; results added to meta-knowledge base"
        rep.stage("historical_analysis", "done", f"{drift['status']}: {drift['message']}{kb_note}", 0.98)

        baseline = None
        if design.is_temporal:
            baseline = persistence_baseline(y_test, preds[best["algorithm"]], spec.horizon or 1)
        by_test = sorted(leaderboard, key=lambda row: row["test"]["mse"])
        recommended_rank = next((i + 1 for i, row in enumerate(by_test)
                                 if row["algorithm"] == rec["recommended"]), None)
        result = {
            "run_id": run_id, "dataset_id": dataset_id, "dataset_name": spec.name, "task_type": design.task_type,
            "target": spec.target, "n_samples": len(design.y), "n_train": len(tr), "n_test": len(te),
            "meta_features": mf, "recommendation": rec, "algorithms": algos, "leaderboard": leaderboard,
            "best_model_id": best["model_id"], "best_algorithm": best["algorithm"],
            "recommended_rank_in_leaderboard": recommended_rank, "champion_decision": champion_decision,
            "latest_forecast": latest_risk, "drift": drift, "data_hash": dhash, "baseline": baseline,
            "duration_seconds": round(time.time() - t_start, 1), "grid": grid,
        }
        store.update_run(run_id, status="completed", progress=1.0, result=result, finished_at=store.now(),
                         message=f"completed in {result['duration_seconds']}s")
        return result
    except Exception as exc:
        for k, st in rep.stages.items():
            if st["status"] == "running":
                st["status"] = "failed"
        store.update_run(run_id, status="failed", error=f"{exc}\n{traceback.format_exc()[-3000:]}",
                         stages=rep.stages, finished_at=store.now(), message=str(exc)[:500])
        raise
