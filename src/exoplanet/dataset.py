"""Build the dataset of (global view, local view, label) for a set of TCEs.

Each star is downloaded once, all of its TCEs are processed, and the views are written to
``<out_dir>/<kepid>.npz``. Raw FITS files are never stored. Stars that already have a file
are skipped, so an interrupted build can simply be re-run.
"""

from __future__ import annotations

import logging
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .lightcurves import DEFAULT_CACHE, get_star
from .preprocess import Ephemeris, make_views, odd_even_sigma, prepare_lightcurve

log = logging.getLogger(__name__)


def ephemeris(row: pd.Series) -> Ephemeris:
    return Ephemeris(
        period=float(row["tce_period"]),
        t0=float(row["tce_time0bk"]),
        duration=float(row["tce_duration"]) / 24.0,  # catalog gives hours
    )


def process_star(
    kepid: int,
    tces: pd.DataFrame,
    session: requests.Session | None = None,
    cache_dir: Path | None = DEFAULT_CACHE,
) -> dict[str, np.ndarray]:
    """Load (or download) one star and return stacked views for every processable TCE."""
    segments = [(s.time, s.flux) for s in get_star(kepid, session, cache_dir)]
    if not segments:
        raise ValueError("no light-curve data")
    ephs = {row.tce_id: ephemeris(row._asdict()) for row in tces.itertuples(index=False)}
    ids, glob, loc, odd_even = [], [], [], []
    for tid, eph in ephs.items():
        others = [e for t, e in ephs.items() if t != tid]
        try:
            time, flux = prepare_lightcurve(segments, eph, others)
            g, lv = make_views(time, flux, eph)
        except ValueError as exc:
            log.warning("TCE %s skipped: %s", tid, exc)
            continue
        ids.append(tid)
        glob.append(g.astype(np.float32))
        loc.append(lv.astype(np.float32))
        odd_even.append(odd_even_sigma(time, flux, eph))
    if not ids:
        raise ValueError("no TCE could be processed")
    return {
        "tce_id": np.array(ids),
        "global_view": np.stack(glob),
        "local_view": np.stack(loc),
        "odd_even_sigma": np.array(odd_even, dtype=np.float32),
    }


def _work(
    kepid: int, tces: pd.DataFrame, out_dir: Path, retries: int, cache_dir: Path | None
) -> None:
    """Process one star and write its views atomically (runs in a worker process)."""
    with requests.Session() as session:
        for attempt in range(retries + 1):
            try:
                arrays = process_star(kepid, tces, session, cache_dir)
                break
            except (requests.RequestException, OSError) as exc:
                if attempt == retries:
                    raise
                log.info("star %d: retry after %s", kepid, exc)
                time.sleep(2.0 * (attempt + 1))
    tmp = out_dir / f"{int(kepid):09d}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out_dir / f"{int(kepid):09d}.npz")  # atomic: no half-written files


def build(
    catalog: pd.DataFrame,
    out_dir: str | Path = "data/processed",
    workers: int = 8,
    retries: int = 2,
    cache_dir: Path | None = DEFAULT_CACHE,
) -> pd.DataFrame:
    """Process every star in ``catalog`` (resumable). Returns a table of failures.

    Uses processes, not threads: parsing FITS and fitting splines is CPU-bound and
    threads would serialise on the GIL.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {k: g for k, g in catalog.groupby("kepid")}
    todo = [k for k in groups if not (out_dir / f"{int(k):09d}.npz").exists()]
    # Random order: if the build is stopped early, what is done is an unbiased sample.
    np.random.default_rng(0).shuffle(todo)
    log.info(
        "%d stars total, %d already done, %d to do", len(groups), len(groups) - len(todo), len(todo)
    )

    failures = []
    start = time.time()
    # "spawn" (not fork): forking a process that already runs threads (e.g. after
    # TensorFlow or a notebook kernel was loaded) can deadlock the children.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = {pool.submit(_work, k, groups[k], out_dir, retries, cache_dir): k for k in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            kepid = futures[fut]
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001 - record any failure and keep going
                failures.append({"kepid": kepid, "error": f"{type(exc).__name__}: {exc}"})
            if i % 25 == 0 or i == len(todo):
                rate = i / (time.time() - start)
                eta = (len(todo) - i) / rate / 60 if rate else float("nan")
                log.info(
                    "%d/%d stars (%.1f/s, ETA %.0f min, %d failed)",
                    i,
                    len(todo),
                    rate,
                    eta,
                    len(failures),
                )
    fail_df = pd.DataFrame(failures, columns=["kepid", "error"])
    if len(fail_df):
        fail_df.to_csv(out_dir / "failures.csv", index=False)
    return fail_df


def load(catalog: pd.DataFrame, processed_dir: str | Path = "data/processed") -> pd.DataFrame:
    """Join processed views with the catalog.

    Returns the catalog rows that have views, with two extra object columns
    ``global_view`` and ``local_view`` (one numpy array per row) and the scalar
    ``odd_even_sigma`` (NaN for files built before it existed).
    """
    processed_dir = Path(processed_dir)
    rows = []
    for path in sorted(processed_dir.glob("[0-9]*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as z:
            oe = z["odd_even_sigma"] if "odd_even_sigma" in z else np.full(len(z["tce_id"]), np.nan)
            for tid, g, lv, o in zip(
                z["tce_id"], z["global_view"], z["local_view"], oe, strict=True
            ):
                rows.append(
                    {"tce_id": str(tid), "global_view": g, "local_view": lv, "odd_even_sigma": o}
                )
    views = pd.DataFrame(rows, columns=["tce_id", "global_view", "local_view", "odd_even_sigma"])
    return catalog.merge(views, on="tce_id", how="inner").reset_index(drop=True)


def to_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack views into ``(N, 2001, 1)``, ``(N, 201, 1)`` arrays plus labels."""
    xg = np.stack(df["global_view"].to_numpy())[..., None].astype(np.float32)
    xl = np.stack(df["local_view"].to_numpy())[..., None].astype(np.float32)
    return xg, xl, df["label"].to_numpy().astype(np.float32)
