"""AstroNet: two-branch 1D CNN (Shallue & Vanderburg 2018, fig. 5).

* Global branch (2001 bins): 5 blocks of [conv5 x2 -> maxpool5/2], 16..256 filters.
* Local branch  (201 bins):  2 blocks of [conv5 x2 -> maxpool7/2], 16 and 32 filters.
* Both are flattened, concatenated and passed through 4 dense layers of 512 units,
  ending in a single sigmoid unit = P(planet).
"""

from __future__ import annotations

import keras
from keras import layers


def _branch(x, filters: list[int], pool_size: int, name: str):
    for i, f in enumerate(filters):
        x = layers.Conv1D(f, 5, padding="same", activation="relu", name=f"{name}_conv{i}a")(x)
        x = layers.Conv1D(f, 5, padding="same", activation="relu", name=f"{name}_conv{i}b")(x)
        x = layers.MaxPooling1D(pool_size, strides=2, name=f"{name}_pool{i}")(x)
    return layers.Flatten(name=f"{name}_flat")(x)


def build_astronet(
    global_len: int = 2001,
    local_len: int = 201,
    dense_units: int = 512,
    dense_layers: int = 4,
    dropout: float = 0.0,
    learning_rate: float = 1e-5,
) -> keras.Model:
    g_in = keras.Input((global_len, 1), name="global_view")
    l_in = keras.Input((local_len, 1), name="local_view")
    g = _branch(g_in, [16, 32, 64, 128, 256], 5, "global")
    lo = _branch(l_in, [16, 32], 7, "local")
    x = layers.Concatenate(name="concat")([g, lo])
    for i in range(dense_layers):
        x = layers.Dense(dense_units, activation="relu", name=f"dense{i}")(x)
        if dropout:
            x = layers.Dropout(dropout, name=f"dropout{i}")(x)
    # float32 output even under mixed precision, so the sigmoid/log-loss stay stable.
    out = layers.Dense(1, activation="sigmoid", dtype="float32", name="p_planet")(x)
    model = keras.Model([g_in, l_in], out, name="astronet")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"), keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    return model
