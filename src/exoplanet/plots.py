"""Figures used by the notebooks and the README."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .preprocess import LOCAL_HALF_WIDTH

COLORS = {"PC": "#2a6f97", "AFP": "#c8553d", "NTP": "#7d7d7d"}
LABEL_NAMES = {
    "PC": "Planet candidate",
    "AFP": "Astrophysical false positive",
    "NTP": "Non-transiting phenomenon",
}


def plot_views(row: pd.Series, axes=None, title: str | None = None):
    """Global and local view of one TCE side by side."""
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(11, 2.6), gridspec_kw={"width_ratios": [2.2, 1]})
    color = COLORS.get(row["av_training_set"], "k")
    g, loc = row["global_view"], row["local_view"]
    axes[0].plot(np.linspace(-0.5, 0.5, g.size), g, ".", ms=1.5, color=color)
    axes[0].set_xlabel("phase (orbits)")
    axes[1].plot(
        np.linspace(-LOCAL_HALF_WIDTH, LOCAL_HALF_WIDTH, loc.size), loc, ".", ms=3, color=color
    )
    axes[1].set_xlabel("time from transit (durations)")
    for ax in axes:
        ax.axhline(0, lw=0.5, color="0.7")
        ax.axhline(-1, lw=0.5, color="0.7", ls=":")
        ax.set_ylim(min(-1.6, np.nanmin(loc) - 0.1), 0.8)
    axes[0].set_ylabel("normalised flux")
    if title is None:
        title = (
            f"KIC {row['kepid']} #{row['tce_plnt_num']} · "
            f"{LABEL_NAMES.get(row['av_training_set'], '')}"
            f" · P = {row['tce_period']:.2f} d · depth = {row['tce_depth']:.0f} ppm"
        )
    axes[0].set_title(title, loc="left", fontsize=10)
    return axes


def plot_gallery(df: pd.DataFrame, n_per_class: int = 3, seed: int = 0):
    """A few random examples of each class, one row per TCE."""
    picks = [
        g.sample(min(n_per_class, len(g)), random_state=seed)
        for _, g in df.groupby("av_training_set", sort=False)
    ]
    sel = pd.concat(picks).sort_values(
        "av_training_set", key=lambda s: s.map({"PC": 0, "AFP": 1, "NTP": 2})
    )
    fig, axes = plt.subplots(
        len(sel),
        2,
        figsize=(11, 2.1 * len(sel)),
        gridspec_kw={"width_ratios": [2.2, 1]},
        squeeze=False,
    )
    for ax_row, (_, row) in zip(axes, sel.iterrows(), strict=True):
        plot_views(row, ax_row)
    fig.tight_layout()
    return fig
