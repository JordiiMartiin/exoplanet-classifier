"""Download and preprocess light curves for a random subset of Kepler DR24 stars.

Usage:
    python scripts/build_dataset.py --n-stars 1500 --workers 8

Re-running with the same (or a larger) ``--n-stars`` and seed resumes where it stopped.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from exoplanet.catalog import load_catalog, sample_stars
from exoplanet.dataset import build
from exoplanet.lightcurves import DEFAULT_CACHE


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--n-stars", type=int, default=1500, help="number of random stars (all their TCEs)"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8, help="parallel downloads (be polite to MAST)")
    p.add_argument("--out", default="data/processed")
    p.add_argument(
        "--cache",
        default=str(DEFAULT_CACHE),
        help="raw light-curve cache (re-running the preprocessing needs no download)",
    )
    p.add_argument(
        "--rebuild", action="store_true", help="delete processed views first (keeps the cache)"
    )
    p.add_argument("--kepid", type=int, nargs="*", help="process only these stars (debugging)")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    cat = load_catalog()
    subset = (
        cat[cat["kepid"].isin(args.kepid)]
        if args.kepid
        else sample_stars(cat, args.n_stars, args.seed)
    )
    counts = subset["av_training_set"].value_counts().to_dict()
    logging.info("%d TCEs on %d stars: %s", len(subset), subset["kepid"].nunique(), counts)
    if args.rebuild:
        for f in Path(args.out).glob("*.npz"):
            f.unlink()
    failures = build(subset, args.out, workers=args.workers, cache_dir=Path(args.cache))
    logging.info(
        "done, %d stars failed%s", len(failures), " (see failures.csv)" if len(failures) else ""
    )


if __name__ == "__main__":
    main()
