"""Background job execution: pipeline runs and knowledge-base builds run in one spawned
worker process (keeps TensorFlow and heavy training out of the API process, and keeps
memory bounded on small machines). Progress is written to SQLite and polled by the UI."""
from __future__ import annotations

import multiprocessing as mp
import uuid
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from .registry import store

_executor: ProcessPoolExecutor | None = None


def _get_executor() -> ProcessPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
    return _executor


# ------------------------------------------------------------------ worker entry points
def _pipeline_job(run_id: str, dataset_id: str, algorithms, grid: str, refresh: bool) -> None:
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from .pipeline import run_pipeline

    try:
        run_pipeline(dataset_id, algorithms=algorithms, grid=grid, refresh=refresh, run_id=run_id)
    except Exception:
        pass  # failure details are already stored on the run record


def _kb_job(run_id: str, force: bool, only: list[str] | None) -> None:
    import os
    import traceback

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from .meta.build_kb import build_knowledge_base

    store.update_run(run_id, status="running", started_at=store.now())
    log: list[str] = []

    def echo(msg: str):
        log.append(msg)
        store.update_run(run_id, message=msg[:500])

    def progress(p: float, msg: str):
        store.update_run(run_id, progress=round(p, 3), stage=msg)

    try:
        out = build_knowledge_base(only, force=force, echo=echo, progress=progress)
        store.update_run(run_id, status="completed", progress=1.0, finished_at=store.now(),
                         result={"processed": out["processed"], "failed": out["failed"],
                                 "skipped": len(out["skipped"]), "log": log[-200:]},
                         message=f"knowledge base updated: {len(out['processed'])} processed, "
                                 f"{len(out['failed'])} failed")
    except Exception as exc:
        store.update_run(run_id, status="failed", error=traceback.format_exc()[-3000:], finished_at=store.now(),
                         message=str(exc)[:500])


def _meta_job(run_id: str) -> None:
    import traceback

    from .meta.meta_model import train_meta_model

    store.update_run(run_id, status="running", started_at=store.now(), message="training meta-model")
    try:
        ev = train_meta_model(evaluate=True)
        store.update_run(run_id, status="completed", progress=1.0, finished_at=store.now(),
                         message="meta-model retrained" if ev else "not enough knowledge-base data yet",
                         result={"n_datasets": ev["n_datasets"] if ev else 0})
    except Exception as exc:
        store.update_run(run_id, status="failed", error=traceback.format_exc()[-3000:], finished_at=store.now(),
                         message=str(exc)[:500])


# ------------------------------------------------------------------ submission
def _submit(run_id: str, fn, *args) -> None:
    global _executor
    try:
        fut = _get_executor().submit(fn, *args)
    except BrokenProcessPool:
        _executor = None
        fut = _get_executor().submit(fn, *args)

    def _done(f):
        exc = f.exception()
        if exc is not None:  # worker crashed (e.g. killed for memory)
            run = store.get_run(run_id)
            if run and run["status"] in ("queued", "running"):
                store.update_run(run_id, status="failed", error=f"worker crashed: {exc!r}", finished_at=store.now())

    fut.add_done_callback(_done)


def submit_pipeline(dataset_id: str, algorithms="all", grid: str = "full", refresh: bool = False) -> dict:
    run_id = uuid.uuid4().hex[:12]
    run = store.create_run(run_id, dataset_id, {"algorithms": algorithms, "grid": grid, "refresh": refresh})
    _submit(run_id, _pipeline_job, run_id, dataset_id, algorithms, grid, refresh)
    return run


def submit_kb_build(force: bool = False, only: list[str] | None = None) -> dict:
    run_id = "kb-" + uuid.uuid4().hex[:8]
    run = store.create_run(run_id, None, {"force": force, "only": only}, kind="kb_build")
    _submit(run_id, _kb_job, run_id, force, only)
    return run


def submit_meta_retrain() -> dict:
    run_id = "meta-" + uuid.uuid4().hex[:8]
    run = store.create_run(run_id, None, {}, kind="meta_retrain")
    _submit(run_id, _meta_job, run_id)
    return run


def shutdown() -> None:
    if _executor is not None:
        _executor.shutdown(wait=False, cancel_futures=True)
