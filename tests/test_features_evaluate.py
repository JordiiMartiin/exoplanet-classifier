import numpy as np
import pandas as pd
import pytest

from exoplanet.evaluate import bootstrap_ci, metrics, recall_at_precision
from exoplanet.features import (
    CATALOG_FEATURES,
    VIEW_FEATURES,
    catalog_features,
    view_features,
)
from exoplanet.preprocess import GLOBAL_BINS, LOCAL_BINS


def _views(secondary: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    g = np.zeros(GLOBAL_BINS)
    g[GLOBAL_BINS // 2 - 3 : GLOBAL_BINS // 2 + 4] = -1.0
    g[:5] = -secondary  # eclipse at phase -0.5
    loc = np.zeros(LOCAL_BINS)
    loc[LOCAL_BINS // 2 - 12 : LOCAL_BINS // 2 + 13] = -1.0
    return g, loc


def test_view_features_detect_secondary_eclipse():
    planet = dict(zip(("global_view", "local_view"), _views(0.0), strict=True))
    binary = dict(zip(("global_view", "local_view"), _views(0.4), strict=True))
    feats = view_features(pd.DataFrame([planet, binary]))
    assert list(feats.columns) == VIEW_FEATURES
    assert feats.loc[0, "secondary_depth"] == pytest.approx(0.0)
    assert feats.loc[1, "secondary_depth"] == pytest.approx(0.4)
    assert feats.loc[0, "local_asymmetry"] == pytest.approx(0.0)  # symmetric box
    assert feats.loc[0, "local_width"] == pytest.approx(25 / LOCAL_BINS)


def test_catalog_features_columns_and_logs():
    row = {
        "tce_period": 10.0,
        "tce_duration": 3.0,
        "tce_depth": 1000.0,
        "tce_model_snr": 0.0,  # clipped before log
        "tce_prad": 1.0,
        "tce_max_mult_ev": 100.0,
        "tce_impact": 0.3,
        "tce_num_transits": 50,
        "tce_ror": 0.01,
        "tce_dor": 20.0,
        "tce_steff": 5700,
        "tce_slogg": 4.4,
        "tce_sradius": 1.0,
    }
    feats = catalog_features(pd.DataFrame([row]))
    assert list(feats.columns) == CATALOG_FEATURES
    assert feats.loc[0, "log_tce_period"] == pytest.approx(1.0)
    assert np.isfinite(feats.to_numpy()).all()


def test_metrics_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    perfect = metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert perfect["auc"] == 1 and perfect["accuracy"] == 1 and perfect["recall"] == 1
    inverted = metrics(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert inverted["auc"] == 0 and inverted["precision"] == 0


def test_recall_at_precision():
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert recall_at_precision(y, s, 1.0) == pytest.approx(2 / 3)  # top 2 are both planets
    assert recall_at_precision(y, s, 0.75) == pytest.approx(1.0)  # top 4: 3/4 precision
    assert recall_at_precision(np.zeros(3), s[:3], 0.5) == 0.0


def test_bootstrap_ci_contains_point_estimate_and_narrows_with_n():
    rng = np.random.default_rng(0)

    def sample(n):
        y = rng.integers(0, 2, n)
        return y, y + rng.normal(0, 1.0, n), np.arange(n)

    y, s, g = sample(200)
    ci = bootstrap_ci(y, s, g, n_boot=300)
    point = metrics(y, s)["auc"]
    assert ci["auc"][0] < point < ci["auc"][1]
    y2, s2, g2 = sample(5000)
    ci2 = bootstrap_ci(y2, s2, g2, n_boot=300)
    assert ci2["auc"][1] - ci2["auc"][0] < ci["auc"][1] - ci["auc"][0]


def test_bootstrap_resamples_whole_groups():
    # Two stars, each with identical TCEs: any resample contains only whole stars.
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.9, 0.1, 0.1])
    ci = bootstrap_ci(y, s, np.array([1, 1, 2, 2]), n_boot=200)
    assert ci["auc"] == (1.0, 1.0)
