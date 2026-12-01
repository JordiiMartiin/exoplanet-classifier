# exoplanet-classifier

Small-scale replication of AstroNet (Shallue & Vanderburg 2018) on the Kepler DR24 TCEs.
Portfolio project: code, README, commits and comments in **English**.

## Environment
- Python venv: `~/.venvs/exoplanet` (outside /mnt/c on purpose: WSL is slow on the Windows disk).
  Run everything as `~/.venvs/exoplanet/bin/python ...`; the package is installed editable.
- Raw light-curve cache: `~/.cache/exoplanet/lightcurves` (~6.5 GB, one .npz per star).
  Re-processing after a change to `preprocess.py`: `python scripts/build_dataset.py --n-stars 100000 --rebuild`
  (no download, ~4 min on 12 cores).
- GPU: RTX 3070 8 GB, TensorFlow 2.22 / Keras 3.

## Commands
- Tests: `pytest` (all, ~40 s) or `pytest -m "not slow"` (no TensorFlow, ~15 s). The PostToolUse
  hook in `.claude/settings.json` runs the fast set after every edit under `src/` or `tests/`.
- Lint: `ruff check . && ruff format --check .` (CI runs both plus pytest without TensorFlow).
- Pipeline: `make data`, `make train`, `make figures`, `make notebooks` (see Makefile).
- Notebooks are generated from `notebooks/make_notebooks.py`; edit that file, not the .ipynb.

## Rules that protect the results
- Splits and CV folds are **by star** (`kepid`). Never split TCEs at random.
- Tune with `scripts/train.py ... --val-only` (it writes nothing to `results/`). The test set is
  evaluated once per final model. `--seed` also changes the star split, not only the initialisation.
  For the RF, `--val-only` metrics are optimistic (it is fitted on train+val): compare `cv_auc`.
- Do not remove commensurate-period TCEs from a star's light curve (`preprocess.is_commensurate`):
  they are binary secondaries, the main evidence against a planet.
- `data/` and model weights are not committed; `results/*.json|csv` and `results/figures/` are.
