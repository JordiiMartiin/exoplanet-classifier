"""End-to-end test of the dataset build, from a (synthetic) light-curve cache, no network."""

import numpy as np
import pandas as pd
import pytest

from exoplanet.catalog import tce_id
from exoplanet.dataset import build, load, to_arrays
from exoplanet.lightcurves import Segment, save_segments
from exoplanet.preprocess import GLOBAL_BINS, LOCAL_BINS, Ephemeris


@pytest.fixture
def cached_stars(tmp_path, make_lc):
    """Two cached stars: one with two planets, one with a single TCE."""
    cache = tmp_path / "cache"
    rows = []
    specs = {
        101: [Ephemeris(7.3, 133.1, 0.2), Ephemeris(11.0, 135.0, 0.3)],
        202: [Ephemeris(3.1, 131.0, 0.1)],
    }
    for kepid, ephs in specs.items():
        flux = None
        for i, eph in enumerate(ephs):
            t, f = make_lc(eph, depth=2e-3, seed=kepid + i, trend_amp=0.0 if i else 0.01)
            flux = f if flux is None else flux * f / 5000.0
            rows.append(
                {
                    "kepid": kepid,
                    "tce_plnt_num": i + 1,
                    "tce_id": tce_id(kepid, i + 1),
                    "tce_period": eph.period,
                    "tce_time0bk": eph.t0,
                    "tce_duration": eph.duration * 24,  # catalog unit: hours
                    "av_training_set": "PC",
                    "label": 1,
                }
            )
        half = t.size // 2
        save_segments(
            cache / f"{kepid:09d}.npz",
            [Segment(t[:half], flux[:half], 1), Segment(t[half:], flux[half:], 2)],
        )
    return pd.DataFrame(rows), cache


def test_build_and_load(tmp_path, cached_stars):
    catalog, cache = cached_stars
    out = tmp_path / "processed"
    failures = build(catalog, out, workers=2, cache_dir=cache)
    assert failures.empty
    assert sorted(p.name for p in out.glob("*.npz")) == ["000000101.npz", "000000202.npz"]

    df = load(catalog, out)
    assert len(df) == 3 and set(df["tce_id"]) == set(catalog["tce_id"])
    xg, xl, y = to_arrays(df)
    assert xg.shape == (3, GLOBAL_BINS, 1) and xl.shape == (3, LOCAL_BINS, 1)
    assert xg.dtype == np.float32 and y.tolist() == [1.0, 1.0, 1.0]
    assert (df["odd_even_sigma"] < 5).all()  # identical synthetic transits
    # Every view has its transit at the centre, normalised to depth -1.
    assert np.allclose(xl.min(axis=1), -1.0)
    for view in xl[..., 0]:
        assert abs(np.flatnonzero(view < -0.5).mean() - LOCAL_BINS // 2) <= 2


def test_build_is_resumable_and_records_failures(tmp_path, cached_stars, monkeypatch):
    catalog, cache = cached_stars
    out = tmp_path / "processed"
    build(catalog[catalog["kepid"] == 101], out, workers=1, cache_dir=cache)
    mtime = (out / "000000101.npz").stat().st_mtime_ns

    # A star with no cache entry and no network access must fail cleanly, not crash.
    missing = catalog.iloc[[0]].assign(kepid=999, tce_id=tce_id(999, 1))
    bad_cache = tmp_path / "empty_cache"
    bad_cache.mkdir()
    for f in cache.glob("*.npz"):
        (bad_cache / f.name).write_bytes(f.read_bytes())
    monkeypatch.setenv("EXOPLANET_MAST_ROOT", "http://127.0.0.1:9")  # closed port
    failures = build(pd.concat([catalog, missing]), out, workers=1, retries=0, cache_dir=bad_cache)
    assert (out / "000000101.npz").stat().st_mtime_ns == mtime  # not recomputed
    assert (out / "000000202.npz").exists()
    assert failures["kepid"].tolist() == [999]
    assert (out / "failures.csv").exists()
