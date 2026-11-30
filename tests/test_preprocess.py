import numpy as np
import pytest

from exoplanet.preprocess import (
    GLOBAL_BINS,
    LOCAL_BINS,
    Ephemeris,
    _drop_sparse_knots,
    bin_median,
    detrend,
    fit_spline,
    in_transit,
    is_commensurate,
    normalize_view,
    odd_even_sigma,
    phase_fold,
    process_tce,
    split_on_gaps,
)


def test_split_on_gaps():
    t = np.array([0.0, 0.1, 0.2, 5.0, 5.1, 9.0])
    parts = split_on_gaps(t, t * 2, max_gap=1.0)
    assert [p[0].tolist() for p in parts] == [[0.0, 0.1, 0.2], [5.0, 5.1], [9.0]]
    assert split_on_gaps(np.empty(0), np.empty(0)) == []


def test_phase_fold_centres_transits_at_zero():
    period, t0 = 3.0, 1.0
    transits = t0 + period * np.arange(-2, 5)
    assert np.allclose(phase_fold(transits, period, t0), 0.0)
    ph = phase_fold(np.linspace(-50, 50, 1001), period, t0)
    assert ph.min() >= -period / 2 and ph.max() < period / 2


def test_in_transit_width():
    eph = Ephemeris(period=10.0, t0=0.0, duration=0.5)
    t = np.array([0.0, 0.49, 0.51, 5.0, 10.2])
    assert in_transit(t, eph).tolist() == [True, True, False, False, True]


def test_fit_spline_follows_trend_and_ignores_mask(make_lc, eph):
    t, f = make_lc(eph, depth=0.01, noise=0.0, gap=None)
    trend = fit_spline(t, f, in_transit(t, eph))
    out = ~in_transit(t, eph)
    # Out of transit the spline reproduces the smooth trend almost exactly...
    assert np.max(np.abs(f[out] / trend[out] - 1)) < 1e-3
    # ...and it does not dip into the 1% transit it was told to ignore.
    assert np.median(f[~out] / trend[~out]) < 0.995


def test_drop_sparse_knots_removes_only_what_is_needed():
    t = np.r_[np.linspace(0, 6, 300), np.linspace(9.8, 10, 3)]  # gap, then 3 lonely points
    knots = np.arange(1.0, 10.0, 1.0)
    kept = _drop_sparse_knots(t, knots)
    counts = np.diff(np.searchsorted(t, np.r_[t[0], kept, t[-1]]))
    assert counts.min() >= 4
    # Knots inside the well-sampled part are untouched.
    assert set(np.arange(1.0, 6.0)) <= set(kept.tolist())
    assert _drop_sparse_knots(t, np.array([])).size == 0


def test_fit_spline_robust_to_outliers():
    t = np.linspace(0, 10, 500)
    f = np.ones_like(t)
    f[::50] = 5.0  # flares
    assert np.allclose(fit_spline(t, f), 1.0, atol=1e-6)


def test_fit_spline_tiny_segment_returns_median():
    t = np.arange(5.0)
    f = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.allclose(fit_spline(t, f), 3.0)


def test_detrend_flattens_baseline(make_lc, eph):
    t, f = make_lc(eph)
    time, flux = detrend([(t, f)], eph)
    out = ~in_transit(time, eph)
    assert np.all(np.diff(time) > 0)
    assert abs(np.median(flux[out]) - 1) < 1e-4
    assert np.std(flux[out]) < 3e-4  # trend removed, only ~1e-4 noise left


def test_bin_median_basic_and_interpolation():
    x = np.array([0.1, 0.2, 2.1, 2.2, 3.5])
    y = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    out = bin_median(x, y, num_bins=4, bin_width=1.0, x_min=0.0, x_max=4.0)
    # bins [0,1) [1,2) [2,3) [3,4): the empty second bin gets the median of the others
    assert out.tolist() == [2.0, 6.0, 6.0, 9.0]


def test_bin_median_overlapping_bins():
    x = np.linspace(0, 1, 101)
    out = bin_median(x, x, num_bins=11, bin_width=0.3, x_min=0.0, x_max=1.0)
    assert out.size == 11 and np.all(np.diff(out) > 0)
    assert out[0] == pytest.approx(0.145, abs=0.01) and out[-1] == pytest.approx(0.845, abs=0.01)


@pytest.mark.parametrize("bad", [dict(num_bins=1), dict(bin_width=0.0), dict(x_max=-1.0)])
def test_bin_median_rejects_bad_args(bad):
    kwargs = dict(num_bins=4, bin_width=1.0, x_min=0.0, x_max=4.0) | bad
    with pytest.raises(ValueError):
        bin_median(np.arange(3.0), np.arange(3.0), **kwargs)


def test_normalize_view():
    v = normalize_view(np.array([1.0, 1.0, 1.0, 0.5, 1.0]))
    assert np.median(v) == 0 and v.min() == -1
    flat = normalize_view(np.ones(5))
    assert np.allclose(flat, 0)


def test_process_tce_views(make_lc, eph):
    t, f = make_lc(eph, depth=2e-3)
    g, loc = process_tce([(t, f)], eph)
    assert g.shape == (GLOBAL_BINS,) and loc.shape == (LOCAL_BINS,)
    assert np.isfinite(g).all() and np.isfinite(loc).all()
    # Transit is centred: the dip (bins below -0.5) is centred on the middle bin.
    for view, n in ((loc, LOCAL_BINS), (g, GLOBAL_BINS)):
        dip = np.flatnonzero(view < -0.5)
        assert dip.size > 0 and abs(dip.mean() - n // 2) <= 2
    # Box shape: the local view is ~-1 inside the transit and ~0 outside.
    centre = loc[LOCAL_BINS // 2 - 5 : LOCAL_BINS // 2 + 5]
    edges = np.concatenate([loc[:40], loc[-40:]])
    assert np.median(centre) < -0.8
    assert np.abs(np.median(edges)) < 0.1


def test_process_tce_removes_other_tces(make_lc, eph):
    t, f = make_lc(eph, depth=2e-3)
    other = Ephemeris(period=11.0, t0=135.0, duration=0.3)
    _, f2 = make_lc(other, depth=5e-3, noise=0.0, trend_amp=0.0)
    combined = f * (f2 / 5000.0)  # star with two transiting signals
    g_with, _ = process_tce([(t, combined)], eph)
    g_clean, _ = process_tce([(t, combined)], eph, others=[other])
    # Without removing the deeper second signal, the folded curve gets polluted by it.
    assert np.std(g_clean[: GLOBAL_BINS // 3]) < np.std(g_with[: GLOBAL_BINS // 3])


@pytest.mark.parametrize(
    ("p1", "p2", "expected"),
    [
        (5.0, 5.0005, True),
        (10.0, 5.0, True),
        (5.0, 15.0, True),
        (5.0, 5.1, False),
        (5.0, 7.0, False),
    ],
)
def test_is_commensurate(p1, p2, expected):
    assert is_commensurate(p1, p2) is expected


def test_process_tce_keeps_secondary_eclipse(make_lc, eph):
    """A second TCE with the same period (a binary's secondary eclipse) must stay visible."""
    t, f = make_lc(eph, depth=2e-3)
    secondary = Ephemeris(period=eph.period, t0=eph.t0 + eph.period / 2, duration=eph.duration)
    _, f2 = make_lc(secondary, depth=1e-3, noise=0.0, trend_amp=0.0)
    g, _ = process_tce([(t, f * f2 / 5000.0)], eph, others=[secondary])
    # Secondary eclipse at phase +-0.5 (the edges of the global view) is still there.
    assert min(g[:5].min(), g[-5:].min()) < -0.3


def test_process_tce_no_data_raises(eph):
    with pytest.raises(ValueError):
        process_tce([], eph)


def test_odd_even_sigma_flags_alternating_eclipses():
    """Half-period binary: odd eclipses 1% deep, even ones 0.5%. A planet: all equal."""
    eph = Ephemeris(period=2.0, t0=131.0, duration=0.15)
    t = np.arange(130.0, 220.0, 29.4 / 60 / 24)
    rng = np.random.default_rng(0)
    epoch = np.round((t - eph.t0) / eph.period).astype(int)
    in_tr = np.abs(phase_fold(t, eph.period, eph.t0)) < eph.duration / 2
    noise = rng.normal(0, 5e-4, t.size)
    planet = 1 - 0.01 * in_tr + noise
    binary = 1 - np.where(epoch % 2 == 0, 0.01, 0.005) * in_tr + noise
    assert odd_even_sigma(t, planet, eph) < 3
    assert odd_even_sigma(t, binary, eph) > 20
    assert odd_even_sigma(t[:10], planet[:10], eph) == 0.0  # not enough in-transit data
