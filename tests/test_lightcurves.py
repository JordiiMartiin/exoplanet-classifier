import io

import numpy as np
from astropy.io import fits

from exoplanet.lightcurves import (
    Segment,
    get_star,
    load_segments,
    read_llc,
    save_segments,
    star_dir_url,
)


def fake_llc(quarter: int = 5, n: int = 100) -> bytes:
    """Minimal Kepler-like _llc.fits file with some bad cadences."""
    time = np.linspace(400, 410, n)
    flux = np.full(n, 1000.0)
    quality = np.zeros(n, dtype=np.int32)
    time[3] = np.nan  # missing timestamp
    flux[5] = np.nan  # missing flux
    quality[7] = 128  # flagged cadence (e.g. cosmic ray)
    cols = [
        fits.Column("TIME", "D", array=time),
        fits.Column("PDCSAP_FLUX", "E", array=flux),
        fits.Column("SAP_QUALITY", "J", array=quality),
    ]
    primary = fits.PrimaryHDU()
    primary.header["QUARTER"] = quarter
    buf = io.BytesIO()
    fits.HDUList([primary, fits.BinTableHDU.from_columns(cols)]).writeto(buf)
    return buf.getvalue()


def test_star_dir_url():
    assert star_dir_url(757450).endswith("/0007/000757450/")
    assert star_dir_url(11442793).endswith("/0114/011442793/")


def test_read_llc_drops_bad_cadences():
    seg = read_llc(fake_llc(quarter=7, n=100))
    assert seg.quarter == 7
    assert seg.time.size == 97
    assert np.isfinite(seg.time).all() and np.isfinite(seg.flux).all()


def test_cache_roundtrip(tmp_path):
    segs = [
        Segment(np.linspace(0, 1, 10), np.linspace(5, 6, 10), 1),
        Segment(np.linspace(2, 3, 5), np.linspace(7, 8, 5), 2),
    ]
    path = tmp_path / "000000001.npz"
    save_segments(path, segs)
    back = load_segments(path)
    assert [s.quarter for s in back] == [1, 2]
    for a, b in zip(segs, back, strict=True):
        assert np.array_equal(a.time, b.time)  # time kept in float64
        assert np.allclose(a.flux, b.flux, rtol=1e-6)  # flux stored as float32


def test_get_star_uses_cache_without_network(tmp_path):
    seg = Segment(np.arange(3.0), np.ones(3), 4)
    save_segments(tmp_path / "000000042.npz", [seg])

    class NoNetwork:
        def get(self, *args, **kwargs):
            raise AssertionError("cache hit must not touch the network")

    out = get_star(42, session=NoNetwork(), cache_dir=tmp_path)
    assert len(out) == 1 and out[0].quarter == 4
