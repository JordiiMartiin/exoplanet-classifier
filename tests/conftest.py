import numpy as np
import pytest

from exoplanet.preprocess import Ephemeris

CADENCE = 29.4 / 60 / 24  # Kepler long cadence, days


def box_transit_lc(
    eph: Ephemeris,
    depth: float = 1e-3,
    n_days: float = 90.0,
    noise: float = 1e-4,
    trend_amp: float = 0.01,
    gap: tuple[float, float] | None = (40.0, 42.0),
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic Kepler-like quarter: slow stellar trend * box transits + white noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, n_days, CADENCE) + 130.0  # BKJD-like start
    if gap is not None:
        t = t[(t < t[0] + gap[0]) | (t > t[0] + gap[1])]
    trend = 1.0 + trend_amp * np.sin(2 * np.pi * (t - t[0]) / 25.0)
    in_tr = (
        np.abs(np.mod(t - eph.t0 + eph.period / 2, eph.period) - eph.period / 2) < eph.duration / 2
    )
    flux = trend * (1.0 - depth * in_tr) + rng.normal(0, noise, t.size)
    return t, 5000.0 * flux  # e-/s scale


@pytest.fixture
def eph() -> Ephemeris:
    return Ephemeris(period=7.3, t0=133.1, duration=0.2)


@pytest.fixture
def make_lc():
    return box_transit_lc
