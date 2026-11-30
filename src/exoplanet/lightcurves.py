"""Download Kepler long-cadence light curves straight from the MAST archive.

Going to the archive directory listing is ~10x faster than ``lightkurve.search_lightcurve``
(one HTTP request instead of a catalogue query) and lets us read the FITS files in memory,
so nothing but the processed views ever touches the disk.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

import numpy as np
import requests
from astropy.io import fits

MAST_ROOT = "https://archive.stsci.edu/missions/kepler/lightcurves"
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
    return f"{MAST_ROOT}/{k[:4]}/{k}/"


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
    kepid: int, session: requests.Session | None = None, timeout: float = 60.0
) -> list[Segment]:
    """All quarters of a star, sorted by time. Empty quarters are dropped."""
    own = session is None
    session = session or requests.Session()
    try:
        segments = []
        for url in list_llc_files(kepid, session, timeout):
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            seg = read_llc(resp.content)
            if seg.time.size > 0:
                segments.append(seg)
    finally:
        if own:
            session.close()
    return sorted(segments, key=lambda s: s.time[0])
