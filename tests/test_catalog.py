import numpy as np
import pandas as pd
import pytest

from exoplanet.catalog import assign_splits, load_catalog, sample_stars, tce_id


@pytest.fixture
def fake_catalog(tmp_path) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_stars = 300
    rows = []
    for k in range(1, n_stars + 1):
        for n in range(1, rng.integers(1, 4) + 1):
            rows.append(
                {
                    "kepid": 1_000_000 + k,
                    "tce_plnt_num": n,
                    "tce_period": rng.uniform(1, 100),
                    "av_training_set": rng.choice(["PC", "AFP", "NTP", "UNK"]),
                }
            )
    path = tmp_path / "cat.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return load_catalog(path)


def test_tce_id_is_zero_padded_and_sortable():
    assert tce_id(757450, 1) == "000757450_01"
    assert tce_id(757450, 2) < tce_id(757450, 10) < tce_id(10000000, 1)


def test_load_catalog_labels(fake_catalog):
    assert set(fake_catalog["av_training_set"]) == {"PC", "AFP", "NTP"}  # UNK dropped
    assert (fake_catalog["label"] == (fake_catalog["av_training_set"] == "PC")).all()
    assert fake_catalog["tce_id"].is_unique


def test_splits_have_no_star_in_two_splits(fake_catalog):
    df = assign_splits(fake_catalog, seed=1)
    assert df.groupby("kepid")["split"].nunique().max() == 1
    frac = df.drop_duplicates("kepid")["split"].value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.8, abs=0.02)
    assert frac["val"] == pytest.approx(0.1, abs=0.02)


def test_splits_are_deterministic(fake_catalog):
    a = assign_splits(fake_catalog, seed=3)["split"]
    b = assign_splits(fake_catalog.sample(frac=1, random_state=0).sort_index(), seed=3)["split"]
    assert (a == b).all()


def test_splits_reject_bad_fractions(fake_catalog):
    with pytest.raises(ValueError):
        assign_splits(fake_catalog, fractions=(0.5, 0.2, 0.2))


def test_sample_stars_keeps_whole_stars(fake_catalog):
    sub = sample_stars(fake_catalog, 50, seed=0)
    assert sub["kepid"].nunique() == 50
    full_counts = fake_catalog.groupby("kepid").size()
    assert (sub.groupby("kepid").size() == full_counts[sub["kepid"].unique()]).all()
    assert len(sample_stars(fake_catalog, 10**6)) == len(fake_catalog)
