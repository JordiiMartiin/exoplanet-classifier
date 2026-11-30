"""Generate the notebooks from code (keeps them reviewable as plain Python in git).

Usage:
    python notebooks/make_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_from_light_curve_to_views.ipynb
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


nb01 = [
    md("""
# 01 · From a raw Kepler light curve to the two CNN views

Kepler stared at ~200,000 stars for four years, measuring their brightness every 29.4
minutes. When a planet crosses in front of its star, the brightness drops by a tiny
amount (Earth-Sun: 84 ppm) for a few hours, once per orbit. The Kepler pipeline searches
every light curve for periodic dips and reports each detection as a **Threshold Crossing
Event (TCE)**. Most TCEs are *not* planets: eclipsing binary stars, background binaries
blended with the target, stellar variability, or instrumental artefacts.

This notebook follows one star, **Kepler-90**, through the preprocessing pipeline of
Shallue & Vanderburg (2018).
"""),
    code("""
%matplotlib inline
import matplotlib.pyplot as plt
import numpy as np

from exoplanet.catalog import load_catalog
from exoplanet.dataset import ephemeris
from exoplanet.lightcurves import get_star
from exoplanet.preprocess import detrend, fit_spline, in_transit, make_views, phase_fold, split_on_gaps

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
cat = load_catalog("../data/catalog/dr24_tce.csv")
KEPID = 11442793  # Kepler-90
tce = cat[cat["kepid"] == KEPID].iloc[0]
eph = ephemeris(tce)
tce[["tce_id", "av_training_set", "tce_period", "tce_duration", "tce_depth"]]
"""),
    md("""
## 1. Raw photometry

Each colour is one ~90-day *quarter*. Every quarter the spacecraft rolled 90° and the star
landed on a different CCD, so the flux level jumps. Within a quarter there are slow drifts
(stellar spots, thermal effects). The transit is invisible at this scale.
"""),
    code("""
segments = get_star(KEPID)
fig, ax = plt.subplots(figsize=(11, 3))
for s in segments:
    ax.plot(s.time, s.flux, ".", ms=0.5)
ax.set(xlabel="time (BKJD = BJD - 2454833)", ylabel="PDCSAP flux (e-/s)",
       title=f"Kepler-90: {len(segments)} quarters, {sum(s.time.size for s in segments):,} cadences")
plt.show()
"""),
    md("""
## 2. Removing the stellar trend

Each gap-free chunk gets a cubic spline with a knot every 1.5 days, fitted **ignoring the
in-transit points** (otherwise the spline would partly follow the dip and make it shallower)
and iteratively clipping 3σ outliers. Dividing by the spline leaves a flat light curve
around 1.
"""),
    code("""
s = segments[2]
t, f = split_on_gaps(s.time, s.flux)[0]
mask = in_transit(t, eph)
trend = fit_spline(t, f, mask)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
a1.plot(t, f, ".", ms=1, color="0.5", label="flux")
a1.plot(t[mask], f[mask], ".", ms=3, color="C3", label="masked (in transit)")
a1.plot(t, trend, color="C0", lw=1.5, label="spline trend")
a1.legend(frameon=False, fontsize=8)
a2.plot(t, f / trend, ".", ms=1, color="0.3")
a2.set(xlabel="time (BKJD)", ylabel="relative flux")
plt.show()
"""),
    md("""
## 3. Phase folding

A single transit is buried in noise. Folding all four years on the orbital period stacks
every transit on top of each other, so the signal adds up coherently while the noise
averages out (signal-to-noise grows roughly as √(number of transits)).

The scattered dips away from phase 0 are **other planets** of Kepler-90 (it has eight).
`process_tce` removes them before building the views, except for TCEs whose period is
commensurate with this one, which are usually the secondary eclipse of a binary (see §6).
"""),
    code("""
time, flux = detrend([(s.time, s.flux) for s in segments], eph)
phase = phase_fold(time, eph.period, eph.t0)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.3))
a1.plot(phase, flux, ".", ms=0.5, color="0.4")
a1.set(xlabel="days from transit", ylabel="relative flux", title="whole orbit")
near = np.abs(phase) < 3 * eph.duration
a2.plot(phase[near] * 24, flux[near], ".", ms=2, color="0.4")
a2.set(xlabel="hours from transit", title="zoom on the transit")
plt.show()
"""),
    md("""
## 4. The two views the network sees

The folded curve has a different number of points for every TCE, but a CNN needs fixed-size
inputs. It is therefore binned (median per bin) into:

* **global view**: 2001 bins over the whole orbit. Shows a *secondary eclipse* at phase 0.5,
  the classic signature of an eclipsing binary.
* **local view**: 201 bins over ±4 transit durations. Shows the *shape* of the dip: planets
  give a flat-bottomed U, grazing binaries a V.

Both are shifted to median 0 and scaled so the deepest point is −1, so the network learns
from the *shape*, not the depth.
"""),
    code("""
g, loc = make_views(time, flux, eph)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw={"width_ratios": [2.2, 1]})
a1.plot(np.linspace(-0.5, 0.5, g.size), g, ".", ms=2)
a1.set(xlabel="phase (orbits)", ylabel="normalised flux", title="global view (2001 bins)")
a2.plot(np.linspace(-4, 4, loc.size), loc, ".", ms=3)
a2.set(xlabel="transit durations", title="local view (201 bins)")
plt.show()
"""),
    md("""
## 5. What the three classes look like

Random examples of each label from the processed dataset.
"""),
    code("""
from exoplanet.dataset import load
from exoplanet.plots import plot_gallery

views = load(cat, "../data/processed")
print(f"{len(views):,} TCEs processed:", views["av_training_set"].value_counts().to_dict())
plot_gallery(views, n_per_class=3, seed=7)
plt.show()
"""),
    md("""
## 6. A secondary eclipse

Eclipsing binaries are the most common astrophysical false positive. When the two stars
have different temperatures, the second star passing behind the first produces a
shallower dip half an orbit later. Summarising the global views of each class makes it
visible: the 10th percentile of the AFPs drops at phase ±0.5, where the secondary eclipse
sits, while planet candidates stay flat there. The broad AFP/NTP profiles also show that
many of them have long, V-shaped or sinusoidal dips rather than a short box-shaped transit.
"""),
    code("""
fig, ax = plt.subplots(figsize=(11, 3))
x = np.linspace(-0.5, 0.5, 2001)
for cls, color in (("PC", "#2a6f97"), ("AFP", "#c8553d"), ("NTP", "#7d7d7d")):
    sub = np.stack(views.loc[views["av_training_set"] == cls, "global_view"].to_numpy())
    ax.plot(x, np.median(sub, axis=0), color=color, lw=1, label=f"{cls}: median")
    ax.plot(x, np.percentile(sub, 10, axis=0), color=color, lw=1, ls=":", label=f"{cls}: 10th pct")
ax.set(xlabel="phase (orbits)", ylabel="normalised flux", ylim=(-1.05, 0.3))
ax.legend(frameon=False, ncol=3, fontsize=8)
plt.show()
"""),
]


def write(cells, name: str) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, HERE / name)


if __name__ == "__main__":
    write(nb01, "01_from_light_curve_to_views.ipynb")
    print("notebooks written")
