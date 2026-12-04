"""Model management store (SQLite): pipeline runs, versioned models, champions, the
meta-knowledge base (Fig. 3) and meta-model snapshots."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import contextmanager
from typing import Any

from ..config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, kind TEXT DEFAULT 'pipeline', dataset_id TEXT, status TEXT, stage TEXT,
    message TEXT, progress REAL DEFAULT 0, config TEXT, stages TEXT, result TEXT, error TEXT,
    created_at TEXT, started_at TEXT, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY, run_id TEXT, dataset_id TEXT, algorithm TEXT, version INTEGER,
    params TEXT, cv TEXT, test TEXT, fit_seconds REAL, artifact_dir TEXT, is_champion INTEGER DEFAULT 0,
    data_hash TEXT, extra TEXT, created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_models_dataset ON models(dataset_id);
CREATE TABLE IF NOT EXISTS kb_datasets (
    dataset_id TEXT PRIMARY KEY, name TEXT, domain TEXT, source TEXT, task_type TEXT,
    meta_features TEXT, n_rows INTEGER, status TEXT, error TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS kb_experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id TEXT, algorithm TEXT, params TEXT,
    cv_r2 REAL, cv_mse REAL, test_r2 REAL, test_mse REAL, test_mae REAL, test_rmse REAL,
    fit_seconds REAL, origin TEXT, run_id TEXT, created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_kbexp_dataset ON kb_experiments(dataset_id);
CREATE TABLE IF NOT EXISTS meta_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, n_instances INTEGER, evaluation TEXT,
    artifact_path TEXT
);
"""

JSON_COLS = {"config", "stages", "result", "params", "cv", "test", "extra", "meta_features", "evaluation"}


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.row_factory = sqlite3.Row
    # Default rollback journal: WAL needs shared-memory mmap, which is unreliable on WSL /mnt/* mounts.
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as c:
        c.executescript(SCHEMA)


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    for k in JSON_COLS & d.keys():
        if d[k] is not None:
            d[k] = json.loads(d[k])
    return d


def _dump(v: Any) -> Any:
    return json.dumps(v, default=str) if isinstance(v, (dict, list)) else v


# ------------------------------------------------------------------ runs
def create_run(run_id: str, dataset_id: str | None, config: dict, kind: str = "pipeline") -> dict:
    init_db()
    with connect() as c:
        c.execute("INSERT INTO runs (id, kind, dataset_id, status, stage, progress, config, stages, created_at) "
                  "VALUES (?,?,?,?,?,?,?,?,?)",
                  (run_id, kind, dataset_id, "queued", None, 0.0, _dump(config), _dump({}), now()))
    return get_run(run_id)


def update_run(run_id: str, **fields) -> None:
    if not fields:
        return
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE runs SET {sets} WHERE id=?", [_dump(v) for v in fields.values()] + [run_id])


def get_run(run_id: str) -> dict | None:
    with connect() as c:
        return _row(c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())


def list_runs(dataset_id: str | None = None, limit: int = 100, kind: str | None = None) -> list[dict]:
    q, args = "SELECT id, kind, dataset_id, status, stage, message, progress, config, error, created_at, " \
              "started_at, finished_at FROM runs WHERE 1=1", []
    if dataset_id:
        q += " AND dataset_id=?"
        args.append(dataset_id)
    if kind:
        q += " AND kind=?"
        args.append(kind)
    q += " ORDER BY created_at DESC LIMIT ?"
    args.append(limit)
    with connect() as c:
        return [_row(r) for r in c.execute(q, args).fetchall()]


def fail_stale_runs() -> None:
    """Runs left 'running'/'queued' by a crashed server are marked failed at start-up."""
    init_db()
    with connect() as c:
        c.execute("UPDATE runs SET status='failed', error='interrupted (server restarted)', finished_at=? "
                  "WHERE status IN ('running','queued')", (now(),))


# ------------------------------------------------------------------ models
def next_version(dataset_id: str, algorithm: str) -> int:
    with connect() as c:
        r = c.execute("SELECT MAX(version) FROM models WHERE dataset_id=? AND algorithm=?",
                      (dataset_id, algorithm)).fetchone()
    return int(r[0] or 0) + 1


def add_model(rec: dict) -> None:
    cols = list(rec.keys())
    with connect() as c:
        c.execute(f"INSERT INTO models ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                  [_dump(rec[k]) for k in cols])


def update_model(model_id: str, **fields) -> None:
    if not fields:
        return
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE models SET {sets} WHERE id=?", [_dump(v) for v in fields.values()] + [model_id])


def get_model(model_id: str) -> dict | None:
    with connect() as c:
        return _row(c.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone())


def list_models(dataset_id: str | None = None, run_id: str | None = None, light: bool = True) -> list[dict]:
    cols = ("id, run_id, dataset_id, algorithm, version, params, cv, test, fit_seconds, is_champion, data_hash, "
            "created_at") if light else "*"
    q, args = f"SELECT {cols} FROM models WHERE 1=1", []
    if dataset_id:
        q += " AND dataset_id=?"
        args.append(dataset_id)
    if run_id:
        q += " AND run_id=?"
        args.append(run_id)
    q += " ORDER BY created_at DESC, version DESC"
    with connect() as c:
        return [_row(r) for r in c.execute(q, args).fetchall()]


def get_champion(dataset_id: str) -> dict | None:
    with connect() as c:
        return _row(c.execute("SELECT * FROM models WHERE dataset_id=? AND is_champion=1", (dataset_id,)).fetchone())


def set_champion(model_id: str) -> dict:
    m = get_model(model_id)
    if not m:
        raise KeyError(model_id)
    with connect() as c:
        c.execute("UPDATE models SET is_champion=0 WHERE dataset_id=?", (m["dataset_id"],))
        c.execute("UPDATE models SET is_champion=1 WHERE id=?", (model_id,))
    return get_model(model_id)


# ------------------------------------------------------------------ meta-knowledge base
def upsert_kb_dataset(dataset_id: str, **fields) -> None:
    init_db()
    fields["updated_at"] = now()
    with connect() as c:
        exists = c.execute("SELECT 1 FROM kb_datasets WHERE dataset_id=?", (dataset_id,)).fetchone()
        if exists:
            sets = ", ".join(f"{k}=?" for k in fields)
            c.execute(f"UPDATE kb_datasets SET {sets} WHERE dataset_id=?",
                      [_dump(v) for v in fields.values()] + [dataset_id])
        else:
            cols = ["dataset_id"] + list(fields)
            c.execute(f"INSERT INTO kb_datasets ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                      [dataset_id] + [_dump(v) for v in fields.values()])


def get_kb_dataset(dataset_id: str) -> dict | None:
    init_db()
    with connect() as c:
        return _row(c.execute("SELECT * FROM kb_datasets WHERE dataset_id=?", (dataset_id,)).fetchone())


def list_kb_datasets() -> list[dict]:
    init_db()
    with connect() as c:
        return [_row(r) for r in c.execute("SELECT * FROM kb_datasets ORDER BY dataset_id").fetchall()]


def add_kb_experiment(rec: dict) -> None:
    rec = {**rec, "created_at": now()}
    cols = list(rec)
    with connect() as c:
        c.execute(f"INSERT INTO kb_experiments ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                  [_dump(rec[k]) for k in cols])


def delete_kb_experiments(dataset_id: str, origin: str) -> None:
    with connect() as c:
        c.execute("DELETE FROM kb_experiments WHERE dataset_id=? AND origin=?", (dataset_id, origin))


def list_kb_experiments(dataset_id: str | None = None) -> list[dict]:
    init_db()
    q, args = "SELECT * FROM kb_experiments", []
    if dataset_id:
        q += " WHERE dataset_id=?"
        args.append(dataset_id)
    with connect() as c:
        return [_row(r) for r in c.execute(q + " ORDER BY id", args).fetchall()]


def add_meta_model(n_instances: int, evaluation: dict, artifact_path: str) -> None:
    with connect() as c:
        c.execute("INSERT INTO meta_models (created_at, n_instances, evaluation, artifact_path) VALUES (?,?,?,?)",
                  (now(), n_instances, _dump(evaluation), artifact_path))


def latest_meta_model() -> dict | None:
    init_db()
    with connect() as c:
        return _row(c.execute("SELECT * FROM meta_models ORDER BY id DESC LIMIT 1").fetchone())


def list_meta_models() -> list[dict]:
    init_db()
    with connect() as c:
        return [_row(r) for r in c.execute(
            "SELECT id, created_at, n_instances, evaluation FROM meta_models ORDER BY id DESC").fetchall()]
