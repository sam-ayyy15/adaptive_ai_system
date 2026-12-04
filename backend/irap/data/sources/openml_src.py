"""Datasets from OpenML (https://www.openml.org) — real, curated benchmark data."""
from __future__ import annotations

import pandas as pd

from ...config import RAW_DIR

CTR23_SUITE_ID = 353  # OpenML-CTR23: curated tabular regression benchmark suite (35 datasets)


def _configure():
    import openml

    cache = RAW_DIR / "openml_cache"
    cache.mkdir(parents=True, exist_ok=True)
    try:
        openml.config.set_root_cache_directory(str(cache))
    except AttributeError:  # older client
        openml.config.cache_directory = str(cache)
    return openml


def fetch_openml(data_id: int, target: str | None = None) -> tuple[pd.DataFrame, str, str]:
    """Return (frame incl. target column, target name, dataset name)."""
    openml = _configure()
    ds = openml.datasets.get_dataset(data_id, download_data=True, download_qualities=False,
                                     download_features_meta_data=False)
    target = target or ds.default_target_attribute
    if not target:
        raise ValueError(f"OpenML dataset {data_id} has no default target")
    target = target.split(",")[0]
    X, y, _, _ = ds.get_data(target=target, dataset_format="dataframe")
    df = X.copy()
    df[target] = pd.to_numeric(y, errors="coerce")
    for col in ds.ignore_attribute or []:
        if col in df.columns:
            df = df.drop(columns=col)
    if ds.row_id_attribute and ds.row_id_attribute in df.columns:
        df = df.drop(columns=ds.row_id_attribute)
    return df, target, ds.name


def ctr23_dataset_ids() -> list[int]:
    openml = _configure()
    suite = openml.study.get_suite(CTR23_SUITE_ID)
    return [int(i) for i in suite.data]
