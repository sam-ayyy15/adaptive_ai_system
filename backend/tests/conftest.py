"""Test configuration: every test session uses an isolated IRAP_ROOT (database, artifacts, cache).

All test data are real and available offline:
  * scikit-learn's bundled diabetes dataset (Efron et al., 2004)
  * statsmodels' bundled Mauna Loa weekly CO2 series (Keeling et al., Scripps)
"""
import os
import tempfile
from functools import partial

import pytest

os.environ["IRAP_ROOT"] = tempfile.mkdtemp(prefix="irap_test_")
os.environ.setdefault("IRAP_N_JOBS", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _co2():
    import statsmodels.api as sm

    df = sm.datasets.co2.load_pandas().data.reset_index().rename(columns={"index": "week"})
    return df


@pytest.fixture(scope="session")
def co2_spec():
    from irap.data.catalog import DatasetSpec

    return DatasetSpec(id="co2_test", name="Mauna Loa CO2 (weekly)", domain="Climate", source="statsmodels",
                       url="", citation="Keeling et al.", target="co2", task_type="timeseries",
                       loader=partial(_co2), time_col="week", freq="W", horizon=2, window=12)


@pytest.fixture(scope="session")
def co2_df(co2_spec):
    return co2_spec.loader()
