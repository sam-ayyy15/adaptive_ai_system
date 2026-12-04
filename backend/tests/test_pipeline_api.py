from fastapi.testclient import TestClient

from irap.api.main import app
from irap.pipeline import run_pipeline
from irap.registry import store


def test_pipeline_end_to_end_and_api():
    res = run_pipeline("diabetes", algorithms=["linear_regression", "elastic_net", "random_forest"], grid="kb")
    assert {r["algorithm"] for r in res["leaderboard"]} == {"linear_regression", "elastic_net", "random_forest"}
    assert sum(r["selected"] for r in res["leaderboard"]) == 1
    for r in res["leaderboard"]:
        assert set(r["test"]) >= {"mse", "rmse", "mae", "r2"}
        assert 0.2 < r["test"]["r2"] < 0.7  # diabetes is a hard, noisy regression problem
    champ = store.get_champion("diabetes")
    assert champ is not None and champ["id"] == res["best_model_id"]
    assert store.get_run(res["run_id"])["status"] == "completed"

    with TestClient(app) as c:
        assert c.get("/api/health").json() == {"status": "ok"}
        ids = {d["id"] for d in c.get("/api/datasets").json()}
        assert {"diabetes", "ilinet_nat", "grid_load_de", "sp500_vol"} <= ids
        p = c.post("/api/predict/diabetes", json={"inputs": {"age": 50, "sex": "male", "bmi": 30, "bp": 100}})
        assert p.status_code == 200, p.text
        body = p.json()
        assert body["risk_band"] in {"Low", "Moderate", "High", "Critical"} and 0 <= body["percentile"] <= 100
        rf = next(r["model_id"] for r in res["leaderboard"] if r["algorithm"] == "random_forest")
        ex = c.get(f"/api/models/{rf}/rf-explain?row=3").json()
        assert abs(ex["average"] - ex["rf_prediction"]) < 1e-6 and len(ex["tree_predictions"]) == ex["n_estimators"]
        h = c.get("/api/history/diabetes").json()
        assert h["runs"] and h["drift"]["status"] == "baseline"


def test_flu_season_calendar_and_missing_model():
    import pandas as pd

    from irap.usecases import flu

    # CDC flu season starts in epi-week 40 (early October)
    assert flu._season_of(pd.Timestamp("2026-11-15")) == 2026
    assert flu._season_of(pd.Timestamp("2026-02-01")) == 2025
    assert flu._label(2026) == "2026–27"
    store.init_db()
    if store.get_champion("ilinet_nat") is None:  # test DB has no ILINet model -> clear 404
        with TestClient(app) as c:
            assert c.get("/api/usecases/flu-surge").status_code == 404


def test_plain_summary_grades():
    from irap.api.main import _grade

    assert [_grade(x) for x in (0.95, 0.8, 0.5, 0.1, None)] == ["Excellent", "Good", "Fair", "Hard to predict", "Not trained"]
    store.init_db()
    with TestClient(app) as c:
        rows = c.get("/api/summary").json()
    assert rows and all({"id", "name", "champion"} <= set(r) for r in rows)
    for r in rows:
        if r["champion"]:
            assert r["champion"]["grade"] == _grade(r["champion"]["r2"])
