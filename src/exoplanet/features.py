"""Scalar features for the non-deep-learning baseline.

Two families:

* **catalog**: quantities the Kepler pipeline already fitted (period, depth, SNR, ...).
  A strong but somewhat "unfair" baseline, since they come from an expert-built model.
* **view**: hand-crafted statistics computed from the same global/local views the CNN sees,
  so the RF-vs-CNN comparison is about the *model*, not the information available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocess import GLOBAL_BINS, LOCAL_BINS

# Log-transformed because they span orders of magnitude (trees don't care, but it makes
# the feature-importance plots and any linear model more sensible).
LOG_COLUMNS = [
    "tce_period",
    "tce_duration",
    "tce_depth",
    "tce_model_snr",
    "tce_prad",
    "tce_max_mult_ev",
]
LINEAR_COLUMNS = [
    "tce_impact",
    "tce_num_transits",
    "tce_ror",
    "tce_dor",
    "tce_steff",
    "tce_slogg",
    "tce_sradius",
]
CATALOG_FEATURES = [f"log_{c}" for c in LOG_COLUMNS] + LINEAR_COLUMNS


def catalog_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in LOG_COLUMNS:
        out[f"log_{c}"] = np.log10(df[c].clip(lower=1e-6))
    for c in LINEAR_COLUMNS:
        out[c] = df[c]
    return out


def _view_stats(g: np.ndarray, loc: np.ndarray) -> dict[str, float]:
    c = GLOBAL_BINS // 2
    half = GLOBAL_BINS // 2
    # Secondary eclipse: deepest point away from the primary transit (phase ~0.5 for
    # circular orbits). Eclipsing binaries often show one; planets almost never.
    far = np.r_[g[: c - GLOBAL_BINS // 10], g[c + GLOBAL_BINS // 10 :]]
    lc = LOCAL_BINS // 2
    left, right = loc[:lc], loc[lc + 1 :][::-1]
    out_tr = np.r_[loc[:40], loc[-40:]]
    return {
        "secondary_depth": float(-far.min()),
        "global_std_out": float(np.std(far)),
        "global_half_asym": float(np.mean(np.abs(g[:half] - g[-half:][::-1]))),
        "local_std_out": float(np.std(out_tr)),
        "local_asymmetry": float(np.mean(np.abs(left - right))),  # transits are symmetric
        "local_snr": float(1.0 / (np.std(out_tr) + 1e-6)),
        # Fraction of the local window below half depth ~ transit width (V vs U shape).
        "local_width": float(np.mean(loc < -0.5)),
        "local_bottom_flatness": float(np.std(loc[lc - 5 : lc + 6])),
    }


VIEW_FEATURES = list(_view_stats(np.zeros(GLOBAL_BINS), np.zeros(LOCAL_BINS)))


def view_features(df: pd.DataFrame) -> pd.DataFrame:
    """View statistics plus the odd/even depth test computed during preprocessing."""
    rows = [_view_stats(g, lv) for g, lv in zip(df["global_view"], df["local_view"], strict=True)]
    out = pd.DataFrame(rows, index=df.index, columns=VIEW_FEATURES)
    if "odd_even_sigma" in df:
        # log1p: the significance spans 0 to thousands for deep eclipsing binaries.
        out["log_odd_even_sigma"] = np.log1p(df["odd_even_sigma"].astype(float))
    return out
