import numpy as np

from irap.risk import scoring


def test_percentile_monotonic_and_bounded():
    rng = np.random.default_rng(0)
    prof = scoring.reference_profile(rng.normal(size=5000))
    vals = np.linspace(-5, 5, 50)
    pcts = [scoring.percentile_of(v, prof) for v in vals]
    assert pcts[0] == 0.0 and pcts[-1] == 100.0
    assert all(b >= a for a, b in zip(pcts, pcts[1:]))
    assert abs(scoring.percentile_of(0.0, prof) - 50) < 3


def test_bands_and_interval():
    prof = list(range(101))
    s = scoring.score(95.0, prof, [-2.0, 3.0])
    assert s["risk_band"] == "Critical"
    assert (s["interval"]["low"], s["interval"]["high"], s["interval"]["group"]) == (93.0, 98.0, "global")
    assert scoring.score(10.0, prof)["risk_band"] == "Low"
    assert scoring.score(60.0, prof)["risk_band"] == "Moderate"
    assert scoring.score(80.0, prof)["risk_band"] == "High"


def test_level_conditional_intervals_widen_for_elevated_forecasts():
    # predictions spread over the whole reference range; errors are 10x larger at High/Critical levels
    prof = list(range(101))
    pred = np.tile(np.arange(0.0, 100.0), 4)
    elevated = pred >= 75
    el_vals = 10 * np.linspace(-1, 1, int(elevated.sum()))[[(k * 37) % 100 for k in range(100)]]
    no_vals = np.linspace(-1, 1, int((~elevated).sum()))[[(k * 7) % 300 for k in range(300)]]
    resid = np.empty_like(pred)
    resid[elevated], resid[~elevated] = el_vals, no_vals
    cal = scoring.calibrate_intervals(pred + resid, pred, prof)
    assert cal["elevated"]["n"] == 100 and not cal["elevated"]["pooled"]
    hi = scoring.score(90.0, prof, cal)["interval"]
    lo = scoring.score(20.0, prof, cal)["interval"]
    assert hi["group"] == "elevated" and lo["group"] == "normal"
    assert (hi["high"] - hi["low"]) > 5 * (lo["high"] - lo["low"])
    # honest cross-fitted coverage: level-conditional >= nominal-ish, the fixed-width band under-covers elevated cases
    assert cal["validated_coverage"]["elevated"] >= 85
    assert cal["validated_coverage_fixed_width"]["elevated"] < cal["validated_coverage"]["elevated"]


def test_small_groups_pool_with_global_distribution():
    prof = list(range(101))
    pred = np.arange(0.0, 70.0)  # no elevated forecasts at all
    cal = scoring.calibrate_intervals(pred + 1.0, pred, prof)
    assert cal["elevated"]["pooled"] and cal["elevated"]["q"] == cal["global"]


def test_persistence_baseline():
    from irap.evaluation.metrics import persistence_baseline

    a = np.arange(1.0, 21.0)
    b = persistence_baseline(a, a, horizon=2)
    assert b["naive"]["mae"] == 2.0 and b["model"]["mae"] == 0.0 and b["mae_improvement"] == 1.0


def test_meta_families_group_near_duplicates():
    from irap.meta.meta_model import dataset_family

    assert dataset_family("ilinet_hhs3") == dataset_family("ilinet_nat") == "ilinet"
    assert dataset_family("sp500_vol") == dataset_family("hdfcbank_vol")
    assert dataset_family("grid_load_fr") == "grid_load"
    assert dataset_family("openml_44962") == "openml_44962"
