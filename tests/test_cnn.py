import numpy as np
import pytest

keras = pytest.importorskip("keras")  # TensorFlow is not installed in CI

from exoplanet.models.cnn import build_astronet  # noqa: E402

pytestmark = pytest.mark.slow  # skipped by the edit hook (-m "not slow")


def test_astronet_shapes_and_output_range():
    model = build_astronet(global_len=2001, local_len=201)
    xg = np.random.default_rng(0).normal(size=(4, 2001, 1)).astype("float32")
    xl = np.random.default_rng(1).normal(size=(4, 201, 1)).astype("float32")
    p = model.predict([xg, xl], verbose=0)
    assert p.shape == (4, 1)
    assert np.all((p >= 0) & (p <= 1))
    names = [layer.name for layer in model.layers]
    assert sum(n.startswith("global_conv") for n in names) == 10  # 5 blocks x 2
    assert sum(n.startswith("local_conv") for n in names) == 4  # 2 blocks x 2


def test_astronet_can_overfit_a_tiny_batch():
    """Sanity check: the network must be able to memorise 16 examples."""
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 8, dtype="float32")
    xg = rng.normal(0, 0.1, (16, 2001, 1)).astype("float32")
    xl = rng.normal(0, 0.1, (16, 201, 1)).astype("float32")
    xl[y == 1, 90:111, 0] -= 1.0  # positives get a transit
    model = build_astronet(dense_units=32, dense_layers=1, learning_rate=1e-3)
    model.fit([xg, xl], y, epochs=30, batch_size=16, verbose=0)
    assert model.evaluate([xg, xl], y, verbose=0, return_dict=True)["accuracy"] == 1.0
