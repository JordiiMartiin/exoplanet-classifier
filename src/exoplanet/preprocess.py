"""Light-curve preprocessing, following Shallue & Vanderburg (2018), section 3.

Pipeline for one TCE (period ``P``, epoch ``t0``, duration ``T``):

1. Split every quarter at data gaps and fit a cubic spline to the stellar variability,
   ignoring the in-transit points and clipping outliers iteratively.
2. Divide the flux by the spline, so the out-of-transit baseline is 1.
3. Remove the transits of *other* TCEs on the same star.
4. Phase-fold on ``P`` so that the transit sits at phase 0.
5. Bin the folded curve into two fixed-length "views" (median per bin):
   * global view: 2001 bins covering the whole orbit (shows secondary eclipses);
   * local view:  201 bins covering +-4 transit durations (shows the transit shape).
6. Normalise each view to median 0 and minimum -1.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import LSQUnivariateSpline

GLOBAL_BINS = 2001
LOCAL_BINS = 201
LOCAL_BIN_WIDTH_FACTOR = 0.16  # local bin width, in transit durations
LOCAL_HALF_WIDTH = 4.0  # local view spans +-4 durations


@dataclass(frozen=True)
class Ephemeris:
    """Transit ephemeris of one TCE. ``duration`` is in days (the catalog gives hours)."""

    period: float
    t0: float
    duration: float


def split_on_gaps(
    time: np.ndarray, flux: np.ndarray, max_gap: float = 0.75
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cut a time series wherever two consecutive cadences are more than ``max_gap`` days apart."""
    if time.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(time) > max_gap) + 1
    return list(zip(np.split(time, cuts), np.split(flux, cuts), strict=True))


def phase_fold(time: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Time since the nearest transit, in days, in ``[-P/2, P/2)``."""
    return np.mod(time - t0 + 0.5 * period, period) - 0.5 * period


def in_transit(time: np.ndarray, eph: Ephemeris, width_factor: float = 1.0) -> np.ndarray:
    """Boolean mask of cadences within ``width_factor`` durations of the transit centre.

    ``width_factor = 1`` masks a window twice the transit duration, which leaves margin
    for small errors in the catalogue period/epoch.
    """
    return np.abs(phase_fold(time, eph.period, eph.t0)) < width_factor * eph.duration


def _drop_sparse_knots(t: np.ndarray, knots: np.ndarray, min_points: int = 4) -> np.ndarray:
    """Remove knots until every inter-knot interval holds at least ``min_points`` points.

    Masked transits and data gaps leave empty intervals, which make the least-squares
    spline singular (Schoenberg-Whitney condition). Interval ``i`` lies between knots
    ``i-1`` and ``i``, so merging it with a neighbour means deleting knot ``i`` (or knot
    ``i-1`` for the last interval).
    """
    while knots.size:
        counts = np.diff(np.searchsorted(t, np.concatenate([[t[0]], knots, [t[-1]]])))
        worst = int(np.argmin(counts))
        if counts[worst] >= min_points:
            break
        knots = np.delete(knots, min(worst, knots.size - 1))
    return knots


def fit_spline(
    time: np.ndarray,
    flux: np.ndarray,
    mask: np.ndarray | None = None,
    knot_spacing: float = 1.5,
    n_iter: int = 5,
    sigma: float = 3.0,
) -> np.ndarray:
    """Robust cubic-spline trend of one gap-free segment, evaluated at every ``time``.

    Points where ``mask`` is True (the transit) are not used for the fit. Points more than
    ``sigma`` robust standard deviations from the fit are discarded and the fit is repeated,
    so flares or residual transits do not pull the spline.
    """
    use = np.ones_like(time, dtype=bool) if mask is None else ~mask
    if use.sum() < 8:  # too few points to fit anything sensible
        return np.full_like(flux, np.median(flux))

    trend = np.full_like(flux, np.median(flux[use]))
    for _ in range(n_iter):
        t, f = time[use], flux[use]
        knots = np.arange(t[0] + knot_spacing, t[-1] - knot_spacing / 2, knot_spacing)
        knots = _drop_sparse_knots(t, knots)
        try:
            spline = LSQUnivariateSpline(t, f, knots, k=3)
        except ValueError:
            break  # keep the previous trend
        trend = spline(time)
        resid = flux - trend
        mad = np.median(np.abs(resid[use] - np.median(resid[use])))
        new_use = use & (np.abs(resid) < sigma * 1.4826 * mad) if mad > 0 else use
        if new_use.sum() < 8 or np.array_equal(new_use, use):
            break
        use = new_use
    return trend


def detrend(
    segments: Iterable[tuple[np.ndarray, np.ndarray]],
    eph: Ephemeris,
    max_gap: float = 0.75,
    knot_spacing: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten a light curve (list of ``(time, flux)`` quarters) around one TCE.

    Returns concatenated ``time`` and relative ``flux`` (out-of-transit baseline = 1).
    """
    times, fluxes = [], []
    for qt, qf in segments:
        for t, f in split_on_gaps(np.asarray(qt), np.asarray(qf), max_gap):
            if t.size < 10:
                continue
            trend = fit_spline(t, f, in_transit(t, eph), knot_spacing)
            ok = np.isfinite(trend) & (trend > 0)
            times.append(t[ok])
            fluxes.append(f[ok] / trend[ok])
    if not times:
        return np.empty(0), np.empty(0)
    time = np.concatenate(times)
    order = np.argsort(time)
    return time[order], np.concatenate(fluxes)[order]


def bin_median(
    x: np.ndarray, y: np.ndarray, num_bins: int, bin_width: float, x_min: float, x_max: float
) -> np.ndarray:
    """Median of ``y`` in ``num_bins`` equally spaced (possibly overlapping) bins.

    Bin ``i`` covers ``[x_min + i*step, x_min + i*step + bin_width)`` with ``step`` chosen so
    the last bin ends at ``x_max``. Empty bins get the median of the non-empty ones (the
    out-of-transit baseline): interpolating across a gap would draw a straight ramp that
    the model could mistake for a real feature. ``x`` must be sorted.
    """
    if num_bins < 2:
        raise ValueError("num_bins must be >= 2")
    if bin_width <= 0 or x_max <= x_min:
        raise ValueError("need bin_width > 0 and x_max > x_min")
    bin_width = min(bin_width, x_max - x_min)
    step = (x_max - x_min - bin_width) / (num_bins - 1)
    lo = x_min + step * np.arange(num_bins)
    left = np.searchsorted(x, lo, side="left")
    right = np.searchsorted(x, lo + bin_width, side="left")
    out = np.full(num_bins, np.nan)
    for i in np.flatnonzero(right > left):
        out[i] = np.median(y[left[i] : right[i]])
    empty = np.isnan(out)
    if empty.all():
        raise ValueError("every bin is empty")
    out[empty] = np.median(out[~empty])
    return out


def normalize_view(view: np.ndarray) -> np.ndarray:
    """Shift to median 0 and scale so the minimum is -1 (transit depth = 1)."""
    view = view - np.median(view)
    depth = -view.min()
    if depth <= 0 or not np.isfinite(depth):
        return view  # flat view: nothing to scale
    return view / depth


def make_views(
    time: np.ndarray,
    flux: np.ndarray,
    eph: Ephemeris,
    global_bins: int = GLOBAL_BINS,
    local_bins: int = LOCAL_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Global and local views of a detrended light curve."""
    phase = phase_fold(time, eph.period, eph.t0)
    order = np.argsort(phase)
    phase, flux = phase[order], flux[order]

    half_p = eph.period / 2
    global_view = bin_median(phase, flux, global_bins, eph.period / global_bins, -half_p, half_p)

    half_w = min(LOCAL_HALF_WIDTH * eph.duration, half_p)
    local_view = bin_median(
        phase, flux, local_bins, LOCAL_BIN_WIDTH_FACTOR * eph.duration, -half_w, half_w
    )
    return normalize_view(global_view), normalize_view(local_view)


def is_commensurate(
    p1: float, p2: float, ratios: Sequence[float] = (1, 2, 3, 1 / 2, 1 / 3), tol: float = 2e-3
) -> bool:
    """True if two periods are (almost exactly) equal or in a small integer ratio.

    An eclipsing binary often produces several TCEs with the same period (primary and
    secondary eclipse) or twice/half of it. Those are the *same* system, and the secondary
    eclipse is the best evidence that it is not a planet, so it must not be removed.
    """
    r = p1 / p2
    return any(abs(r / m - 1) < tol for m in ratios)


def prepare_lightcurve(
    segments: Sequence[tuple[np.ndarray, np.ndarray]],
    eph: Ephemeris,
    others: Sequence[Ephemeris] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Detrended light curve of one TCE with the other TCEs' transits removed.

    ``others`` are the remaining TCEs of the same star. Their transits are removed so they
    do not pollute this TCE's folded curve, except for TCEs with a commensurate period,
    which are most likely eclipses of the same binary system (see ``is_commensurate``).
    """
    time, flux = detrend(segments, eph)
    others = [o for o in others if not is_commensurate(o.period, eph.period)]
    if others:
        keep = np.ones_like(time, dtype=bool)
        for other in others:
            keep &= ~in_transit(time, other)
        time, flux = time[keep], flux[keep]
    if time.size == 0:
        raise ValueError("no usable data")
    return time, flux


def odd_even_sigma(time: np.ndarray, flux: np.ndarray, eph: Ephemeris) -> float:
    """Significance (in sigma) of the depth difference between odd and even transits.

    If the pipeline found half the true period of an eclipsing binary, primary and secondary
    eclipses alternate and have different depths; a planet's transits are all the same.
    Uses the central half of each transit. Returns 0 when there is not enough data.
    """
    epoch = np.round((time - eph.t0) / eph.period).astype(np.int64)
    core = np.abs(phase_fold(time, eph.period, eph.t0)) < eph.duration / 4
    depths, errs = [], []
    for parity in (0, 1):
        f = flux[core & (epoch % 2 == parity)]
        if f.size < 3:
            return 0.0
        mad = np.median(np.abs(f - np.median(f)))
        depths.append(1.0 - np.median(f))
        # Standard error of the median ~ 1.253 * sigma / sqrt(n), with sigma = 1.4826 * MAD.
        errs.append(1.253 * 1.4826 * mad / np.sqrt(f.size))
    err = np.hypot(*errs)
    return float(abs(depths[0] - depths[1]) / err) if err > 0 else 0.0


def process_tce(
    segments: Sequence[tuple[np.ndarray, np.ndarray]],
    eph: Ephemeris,
    others: Sequence[Ephemeris] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Full pipeline for one TCE: ``prepare_lightcurve`` then the global and local views."""
    return make_views(*prepare_lightcurve(segments, eph, others), eph)
