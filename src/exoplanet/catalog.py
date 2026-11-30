"""Kepler DR24 Threshold Crossing Event (TCE) catalog.

The labels come from the Autovetter training set (column ``av_training_set``), the same
labels used by Shallue & Vanderburg (2018):

* ``PC``  - planet candidate                      -> positive class
* ``AFP`` - astrophysical false positive (e.g. eclipsing binary) -> negative
* ``NTP`` - non-transiting phenomenon (instrumental noise, etc.)  -> negative
* ``UNK`` - unknown, discarded
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TABLE = "q1_q17_dr24_tce"

COLUMNS = [
    "kepid",
    "tce_plnt_num",
    "tce_period",  # days
    "tce_time0bk",  # epoch of first transit, BKJD (BJD - 2454833)
    "tce_duration",  # hours
    "tce_depth",  # ppm
    "tce_model_snr",
    "tce_impact",
    "tce_prad",  # Earth radii
    "tce_max_mult_ev",
    "tce_num_transits",
    "tce_ror",  # planet/star radius ratio
    "tce_dor",  # semi-major axis / stellar radius
    "tce_steff",
    "tce_slogg",
    "tce_sradius",
    "av_training_set",
]

LABELS = ("PC", "AFP", "NTP")
SPLITS = ("train", "val", "test")


def tce_id(kepid: int, plnt_num: int) -> str:
    """Unique, sortable TCE identifier, e.g. ``011442793_01``."""
    return f"{int(kepid):09d}_{int(plnt_num):02d}"


def fetch_catalog(timeout: float = 120.0) -> pd.DataFrame:
    """Download the labelled DR24 TCE table from the NASA Exoplanet Archive (TAP)."""
    query = (
        f"select {','.join(COLUMNS)} from {TABLE} "
        f"where av_training_set in ({','.join(repr(lab) for lab in LABELS)})"
    )
    resp = requests.get(TAP_URL, params={"query": query, "format": "csv"}, timeout=timeout)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text))


def load_catalog(
    cache: str | Path = "data/catalog/dr24_tce.csv", refresh: bool = False
) -> pd.DataFrame:
    """Return the labelled catalog, downloading it once and caching it as CSV.

    Adds ``tce_id`` and the binary target ``label`` (1 = planet candidate).
    """
    cache = Path(cache)
    if refresh or not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        fetch_catalog().to_csv(cache, index=False)
    df = pd.read_csv(cache)
    df = df[df["av_training_set"].isin(LABELS)].copy()
    df["tce_id"] = [tce_id(k, n) for k, n in zip(df["kepid"], df["tce_plnt_num"], strict=True)]
    df["label"] = (df["av_training_set"] == "PC").astype(np.int8)
    return df.sort_values("tce_id").reset_index(drop=True)


def assign_splits(
    df: pd.DataFrame, fractions: tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 0
) -> pd.DataFrame:
    """Assign train/val/test *by star*.

    All TCEs of the same star go to the same split. Otherwise the model could see one
    planet of a multi-planet system in training and another (with an almost identical
    light curve) in test, which would inflate the test score.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    stars = np.sort(df["kepid"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(stars)
    n_train = round(fractions[0] * len(stars))
    n_val = round(fractions[1] * len(stars))
    split_of = {}
    for i, star in enumerate(stars):
        split_of[star] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    out = df.copy()
    out["split"] = out["kepid"].map(split_of)
    return out


def sample_stars(df: pd.DataFrame, n_stars: int, seed: int = 0) -> pd.DataFrame:
    """Keep every TCE of ``n_stars`` randomly chosen stars.

    Sampling whole stars (instead of TCEs) keeps the natural class balance and means each
    light curve is downloaded once for all of its TCEs.
    """
    stars = np.sort(df["kepid"].unique())
    if n_stars >= len(stars):
        return df.copy()
    chosen = np.random.default_rng(seed).choice(stars, size=n_stars, replace=False)
    return df[df["kepid"].isin(chosen)].copy()
