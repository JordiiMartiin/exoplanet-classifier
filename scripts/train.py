"""Train one model and write its test metrics and per-TCE predictions to ``results/``.

Usage:
    python scripts/train.py rf-catalog      # Random Forest on Kepler pipeline features
    python scripts/train.py rf-views        # Random Forest on features computed from the views
    python scripts/train.py cnn             # AstroNet two-branch CNN
    python scripts/train.py cnn --ensemble 5

Every model is selected on train/val and evaluated **once** on the held-out test stars.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from exoplanet.catalog import assign_splits, load_catalog
from exoplanet.dataset import load, to_arrays
from exoplanet.evaluate import bootstrap_ci, metrics, recall_at_precision
from exoplanet.features import catalog_features, view_features

log = logging.getLogger("train")
RESULTS = Path("results")


def train_rf(
    df: pd.DataFrame, kind: str, n_trials: int, seed: int, save: bool = True
) -> np.ndarray:
    from exoplanet.models.baseline import tune_random_forest

    feats = catalog_features(df) if kind == "catalog" else view_features(df)
    fit = df["split"].isin(["train", "val"]).to_numpy()  # CV replaces the val split
    model, info = tune_random_forest(
        feats[fit].to_numpy(),
        df["label"].to_numpy()[fit],
        df["kepid"].to_numpy()[fit],
        n_trials,
        seed,
    )
    log.info("best RF (%s): %s", kind, info)
    importances = dict(
        sorted(
            zip(feats.columns, model.feature_importances_.round(4).tolist(), strict=True),
            key=lambda kv: -kv[1],
        )
    )
    if save:
        (RESULTS / f"rf-{kind}_params.json").write_text(
            json.dumps({**info, "importances": importances}, indent=2)
        )
    return model.predict_proba(feats.to_numpy())[:, 1]


def train_cnn(
    df: pd.DataFrame,
    ensemble: int,
    epochs: int,
    seed: int,
    lr: float,
    dropout: float,
    save: bool = True,
) -> np.ndarray:
    import keras

    from exoplanet.models.cnn import build_astronet

    xg, xl, y = to_arrays(df)
    tr = (df["split"] == "train").to_numpy()
    va = (df["split"] == "val").to_numpy()
    # Augmentation used in the paper: a transit looks the same played backwards, so the
    # time-reversed views are extra, physically valid training examples.
    xg_tr = np.concatenate([xg[tr], xg[tr][:, ::-1]])
    xl_tr = np.concatenate([xl[tr], xl[tr][:, ::-1]])
    y_tr = np.concatenate([y[tr], y[tr]])

    scores = []
    for m in range(ensemble):
        keras.utils.set_random_seed(seed + m)
        model = build_astronet(learning_rate=lr, dropout=dropout)
        stop = keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=8, restore_best_weights=True
        )
        hist = model.fit(
            [xg_tr, xl_tr],
            y_tr,
            validation_data=([xg[va], xl[va]], y[va]),
            epochs=epochs,
            batch_size=64,
            shuffle=True,
            callbacks=[stop],
            verbose=2,
        )
        best = int(np.argmax(hist.history["val_auc"]))
        log.info(
            "model %d/%d: best epoch %d, val AUC %.4f",
            m + 1,
            ensemble,
            best + 1,
            hist.history["val_auc"][best],
        )
        scores.append(model.predict([xg, xl], batch_size=256, verbose=0).ravel())
        if save:  # --val-only experiments must not overwrite the final model's artefacts
            pd.DataFrame(hist.history).to_csv(RESULTS / f"cnn_history_{m}.csv", index_label="epoch")
            if m == 0:
                model.save(RESULTS / "cnn_0.keras")
        keras.backend.clear_session()
    return np.mean(scores, axis=0)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("model", choices=["rf-catalog", "rf-views", "cnn"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-trials", type=int, default=40, help="Optuna trials (RF)")
    p.add_argument("--ensemble", type=int, default=1, help="number of CNNs to average")
    p.add_argument("--epochs", type=int, default=100, help="max epochs (CNN, early stopping)")
    p.add_argument(
        "--val-only",
        action="store_true",
        help="report validation metrics and do not touch the test set (for tuning)",
    )
    p.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate (CNN)")
    p.add_argument("--dropout", type=float, default=0.2, help="dense-layer dropout (CNN)")
    p.add_argument(
        "--fp32", action="store_true", help="disable mixed precision (CNN, default is fp16)"
    )
    args = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    RESULTS.mkdir(exist_ok=True)

    df = load(assign_splits(load_catalog(), seed=args.seed))
    log.info(
        "%d TCEs with views: %s",
        len(df),
        df.groupby("split")["label"].agg(["size", "sum"]).to_dict("index"),
    )

    t0 = time.time()
    if args.model == "cnn":
        if not args.fp32:
            import keras

            keras.mixed_precision.set_global_policy("mixed_float16")  # ~2x on tensor cores
        score = train_cnn(
            df, args.ensemble, args.epochs, args.seed, args.lr, args.dropout, not args.val_only
        )
    else:
        score = train_rf(df, args.model.split("-")[1], args.n_trials, args.seed, not args.val_only)
    elapsed = time.time() - t0

    if args.val_only:
        if args.model != "cnn":
            log.warning(
                "the RF is fitted on train+val (grouped CV replaces the val split), so the "
                "VAL line below is optimistic: compare settings with the logged cv_auc"
            )
        va = (df["split"] == "val").to_numpy()
        log.info("VAL %s", json.dumps(metrics(df["label"].to_numpy()[va], score[va])))
        return
    test = (df["split"] == "test").to_numpy()
    y_test, s_test = df["label"].to_numpy()[test], score[test]
    res = {
        "model": args.model,
        "ensemble": args.ensemble if args.model == "cnn" else None,
        "train_seconds": round(elapsed, 1),
        "n_tce": {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")},
        "test": metrics(y_test, s_test),
        "test_ci95": bootstrap_ci(y_test, s_test, df["kepid"].to_numpy()[test]),
        "test_recall_at_precision_0.9": recall_at_precision(y_test, s_test, 0.9),
    }
    log.info("TEST %s", json.dumps(res["test"]))
    (RESULTS / f"metrics_{args.model}.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(
        {
            "tce_id": df["tce_id"],
            "kepid": df["kepid"],
            "split": df["split"],
            "av_training_set": df["av_training_set"],
            "label": df["label"],
            "score": score.round(5),
        }
    ).to_csv(RESULTS / f"predictions_{args.model}.csv", index=False)


if __name__ == "__main__":
    main()
