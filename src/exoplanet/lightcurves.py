"""Download Kepler long-cadence light curves straight from the MAST archive.

Going to the archive directory listing is ~10x faster than ``lightkurve.search_lightcurve``
(one HTTP request instead of a catalogue query) and lets us read the FITS files in memory,
so the raw files (~6 MB per star) never touch the disk.

The good cadences of each star are cached as a small ``.npz`` (~0.5 MB: float64 time,
float32 flux) so that the preprocessing can be changed and re-run without downloading
anything again.
"""

from __future__ import annotations

import io
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits

DEFAULT_CACHE = Path(
    os.environ.get("EXOPLANET_CACHE", Path.home() / ".cache/exoplanet/lightcurves")
)
MAST_ROOT = "https://archive.stsci.edu/missions/kepler/lightcurves"


def mast_root() -> str:
    """Archive root URL; overridable with ``EXOPLANET_MAST_ROOT`` (used by the tests)."""
    return os.environ.get("EXOPLANET_MAST_ROOT", MAST_ROOT)


_LLC_RE = re.compile(r"kplr\d{9}-\d{13}_llc\.fits")


@dataclass
class Segment:
    """One quarter of photometry: time in BKJD (days) and PDCSAP flux (e-/s)."""

    time: np.ndarray
    flux: np.ndarray
    quarter: int


def star_dir_url(kepid: int) -> str:
    """MAST directory for a star: ``.../XXXX/XXXXXXXXX/`` (first 4 digits, then all 9)."""
    k = f"{int(kepid):09d}"
    return f"{mast_root()}/{k[:4]}/{k}/"


def list_llc_files(kepid: int, session: requests.Session, timeout: float = 30.0) -> list[str]:
    """URLs of every long-cadence light-curve file of a star."""
    url = star_dir_url(kepid)
    resp = session.get(url, timeout=timeout)
    resp.raise_for_status()
    return [url + name for name in sorted(set(_LLC_RE.findall(resp.text)))]


def read_llc(data: bytes) -> Segment:
    """Parse one ``_llc.fits`` file, keeping only good-quality, finite cadences."""
    with fits.open(io.BytesIO(data), memmap=False) as hdul:
        quarter = int(hdul[0].header.get("QUARTER", -1))
        tab = hdul[1].data
        time = np.asarray(tab["TIME"], dtype=np.float64)
        flux = np.asarray(tab["PDCSAP_FLUX"], dtype=np.float64)
        quality = np.asarray(tab["SAP_QUALITY"])
    good = np.isfinite(time) & np.isfinite(flux) & (quality == 0)
    return Segment(time=time[good], flux=flux[good], quarter=quarter)


def download_star(
    kepid: int,
    session: requests.Session | None = None,
    timeout: float = 60.0,
    threads: int = 3,
) -> list[Segment]:
    """All quarters of a star, sorted by time. Empty quarters are dropped.

    The ~15 quarterly files are fetched with a few threads: the download is limited by
    network latency, not bandwidth or CPU.
    """
    own = session is None
    session = session or requests.Session()

    def fetch(url: str) -> Segment:
        resp = session.get(url, timeout=timeout)
        resp.raise_for_status()
        return read_llc(resp.content)

    try:
        urls = list_llc_files(kepid, session, timeout)
        with ThreadPoolExecutor(max_workers=threads) as pool:
            segments = [seg for seg in pool.map(fetch, urls) if seg.time.size > 0]
    finally:
        if own:
            session.close()
    return sorted(segments, key=lambda s: s.time[0])


def save_segments(path: Path, segments: list[Segment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        time=np.concatenate([s.time for s in segments]),
        flux=np.concatenate([s.flux for s in segments]).astype(np.float32),
        quarter=np.concatenate([np.full(s.time.size, s.quarter, np.int8) for s in segments]),
    )
    tmp.replace(path)


def load_segments(path: Path) -> list[Segment]:
    with np.load(path) as z:
        time, flux, quarter = z["time"], z["flux"].astype(np.float64), z["quarter"]
    cuts = np.flatnonzero(np.diff(quarter) != 0) + 1
    return [
        Segment(time=t, flux=f, quarter=int(q[0]))
        for t, f, q in zip(
            np.split(time, cuts), np.split(flux, cuts), np.split(quarter, cuts), strict=True
        )
        if t.size
    ]


def get_star(
    kepid: int, session: requests.Session | None = None, cache_dir: Path | None = DEFAULT_CACHE
) -> list[Segment]:
    """Light curve of a star from the local cache, downloading it on a cache miss."""
    if cache_dir is None:
        return download_star(kepid, session)
    path = Path(cache_dir) / f"{int(kepid):09d}.npz"
    if path.exists():
        return load_segments(path)
    segments = download_star(kepid, session)
    if segments:
        save_segments(path, segments)
    return segments
