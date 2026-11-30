# Reproduce everything: `make all` (first run downloads ~55 GB of FITS from MAST and keeps a ~6 GB cache).
PY ?= python
# More than the 9,865 labelled stars = the full DR24 training set.
STARS ?= 100000
WORKERS ?= 12
ENSEMBLE ?= 3

.PHONY: all install test lint data train figures notebooks clean

all: data train figures notebooks

install:
	$(PY) -m pip install -e ".[train,dev]"

test:
	$(PY) -m pytest

lint:
	ruff check . && ruff format --check .

data:
	$(PY) scripts/build_dataset.py --n-stars $(STARS) --workers $(WORKERS)

train:
	$(PY) scripts/train.py rf-catalog
	$(PY) scripts/train.py rf-views
	$(PY) scripts/train.py cnn --ensemble $(ENSEMBLE)

figures:
	$(PY) scripts/make_figures.py

notebooks:
	$(PY) notebooks/make_notebooks.py
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace *.ipynb

clean:
	rm -rf data/processed results/*.csv results/*.json results/*.keras
