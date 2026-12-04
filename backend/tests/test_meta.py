from irap.data.catalog import load_dataset
from irap.meta.adaptive import recommend
from irap.meta.features import META_FEATURE_NAMES, extract_meta_features
from irap.meta.rules import eligible_algorithms, evaluate_rules
from irap.preprocessing.design import build_design


def _mf(df, spec):
    return extract_meta_features(df, spec, build_design(df, spec))


def test_meta_features_complete_and_finite():
    df, spec = load_dataset("diabetes")
    mf = _mf(df, spec)
    assert list(mf) == META_FEATURE_NAMES
    assert all(v == v for v in mf.values())  # no NaN
    assert mf["is_temporal"] == 0.0 and mf["missing_cell_ratio"] == 0.0


def test_rules_diabetes_linear_and_co2_temporal(co2_df, co2_spec):
    df, spec = load_dataset("diabetes")
    fired = {r["rule"] for r in evaluate_rules(_mf(df, spec))}
    assert "strong_numeric_correlation" in fired
    mf = _mf(co2_df, co2_spec)
    fired = {r["rule"] for r in evaluate_rules(mf)}
    assert "temporal_dependency" in fired and "lstm" in eligible_algorithms(mf)
    assert recommend(mf)["recommended"] == "lstm"  # rule layer (no meta-model in a fresh test root)


def test_categorical_rule_threshold():
    base = {k: 0.0 for k in META_FEATURE_NAMES}
    base["ljungbox_p"] = 1.0
    assert "categorical_majority" in {r["rule"] for r in evaluate_rules({**base, "cat_ratio": 0.6})}
    assert "categorical_majority" not in {r["rule"] for r in evaluate_rules({**base, "cat_ratio": 0.5})}
    assert "lstm" not in eligible_algorithms(base)
