"""Make the README figures and the results table from ``results/``.

Usage:
    python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from exoplanet.catalog import assign_splits, load_catalog  # noqa: E402
from exoplanet.dataset import load  # noqa: E402
from exoplanet.plots import COLORS, plot_gallery, plot_views  # noqa: E402

RESULTS = Path("results")
FIG = RESULTS / "figures"
MODELS = {
    "cnn": ("AstroNet CNN (views)", "#2a6f97"),
    "rf-views": ("Random Forest (view features)", "#e09f3e"),
    "rf-catalog": ("Random Forest (Kepler pipeline features)", "#7d7d7d"),
}
PAPER = {"auc": 0.988, "accuracy": 0.960, "precision": None, "recall": None}


def available_models() -> dict[str, pd.DataFrame]:
    out = {}
    for name in MODELS:
        path = RESULTS / f"predictions_{name}.csv"
        if path.exists():
            out[name] = pd.read_csv(path)
    return out


def roc_pr(preds: dict[str, pd.DataFrame]) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, df in preds.items():
        test = df[df["split"] == "test"]
        label, color = MODELS[name]
        auc = json.loads((RESULTS / f"metrics_{name}.json").read_text())["test"]["auc"]
        fpr, tpr, _ = roc_curve(test["label"], test["score"])
        a1.plot(fpr, tpr, color=color, lw=2, label=f"{label}  AUC {auc:.3f}")
        prec, rec, _ = precision_recall_curve(test["label"], test["score"])
        a2.plot(rec, prec, color=color, lw=2, label=label)
    a1.plot([0, 1], [0, 1], ls=":", color="0.6")
    a1.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (test stars)")
    a2.set(xlabel="recall", ylabel="precision", title="Precision-recall (test stars)")
    a2.set_ylim(0, 1.02)
    a1.legend(loc="lower right", fontsize=8, frameon=False)
    for ax in (a1, a2):
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "roc_pr.png", dpi=150)
    plt.close(fig)


def score_hist(df: pd.DataFrame, name: str) -> None:
    test = df[df["split"] == "test"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.linspace(0, 1, 26)
    for cls in ("PC", "AFP", "NTP"):
        s = test.loc[test["av_training_set"] == cls, "score"]
        ax.hist(s, bins=bins, histtype="step", lw=2, color=COLORS[cls], label=f"{cls} (n={len(s)})")
    ax.set_yscale("log")
    ax.axvline(0.5, ls=":", color="0.5")
    ax.set(
        xlabel="predicted P(planet)", ylabel="TCEs (log)", title=f"{MODELS[name][0]}: test scores"
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / f"scores_{name}.png", dpi=150)
    plt.close(fig)


def worst_errors(df: pd.DataFrame, views: pd.DataFrame, name: str, n: int = 3) -> None:
    """Most confident mistakes on the test set: often the most instructive figures."""
    test = views.merge(df.loc[df["split"] == "test", ["tce_id", "score"]], on="tce_id")
    fn = test[test["label"] == 1].nsmallest(n, "score")
    fp = test[test["label"] == 0].nlargest(n, "score")
    sel = pd.concat([fp, fn])
    fig, axes = plt.subplots(
        len(sel),
        2,
        figsize=(11, 2.1 * len(sel)),
        gridspec_kw={"width_ratios": [2.2, 1]},
        squeeze=False,
    )
    for ax_row, (_, row) in zip(axes, sel.iterrows(), strict=True):
        kind = "false positive" if row["label"] == 0 else "missed planet"
        title = (
            f"{kind}: KIC {row['kepid']} #{row['tce_plnt_num']} ({row['av_training_set']}), "
            f"score {row['score']:.2f}, P = {row['tce_period']:.2f} d"
        )
        plot_views(row, ax_row, title=title)
    fig.tight_layout()
    fig.savefig(FIG / f"errors_{name}.png", dpi=110)
    plt.close(fig)


def results_table() -> str:
    lines = [
        "| Model | AUC | Avg. precision | Accuracy | Precision | Recall | Recall @ 90% prec. |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, (label, _) in MODELS.items():
        path = RESULTS / f"metrics_{name}.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        t = m["test"]
        if m.get("ensemble", 1) and m.get("ensemble", 1) > 1:
            label += f", ensemble of {m['ensemble']}"
        lines.append(
            f"| {label} | {t['auc']:.3f} | {t['average_precision']:.3f} | {t['accuracy']:.3f} | "
            f"{t['precision']:.3f} | {t['recall']:.3f} | {m['test_recall_at_precision_0.9']:.3f} |"
        )
    lines.append("| *Shallue & Vanderburg 2018 (AstroNet)* | *0.988* | – | *0.960* | – | – | – |")
    return "\n".join(lines)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    views = load(assign_splits(load_catalog()))
    fig = plot_gallery(views, n_per_class=2, seed=3)
    fig.savefig(FIG / "gallery.png", dpi=110)
    plt.close(fig)

    preds = available_models()
    if preds:
        roc_pr(preds)
        for name, df in preds.items():
            score_hist(df, name)
        if "cnn" in preds:
            worst_errors(preds["cnn"], views, "cnn")
        table = results_table()
        (RESULTS / "summary.md").write_text(table + "\n")
        print(table)
    print(f"figures written to {FIG}/")


if __name__ == "__main__":
    main()
