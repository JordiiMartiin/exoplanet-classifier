# exoplanet-classifier

**Finding planets in Kepler light curves with a 1D CNN: a from-scratch replication of
AstroNet ([Shallue & Vanderburg 2018](https://arxiv.org/abs/1712.05044)).**

[![CI](https://github.com/JordiiMartiin/exoplanet-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/JordiiMartiin/exoplanet-classifier/actions/workflows/ci.yml)

**[Versión en español al final](#versión-en-español)**

The Kepler space telescope monitored ~200,000 stars for four years. Its pipeline flagged
every periodic dip in brightness as a *Threshold Crossing Event* (TCE), but most TCEs are
not planets: eclipsing binaries, blended background stars, stellar variability or
instrumental noise. This project downloads the raw photometry of **all 15,737 labelled
TCEs** of the DR24 catalogue, rebuilds the AstroNet preprocessing, and trains a two-branch
CNN to tell planets from impostors, compared against two Random Forest baselines.

<p align="center"><img src="results/figures/gallery.png" width="85%"></p>
<p align="center"><em>Global view (whole orbit) and local view (zoom on the transit) of two
TCEs of each class. Planet candidates (blue) show a short U-shaped dip; the eclipsing
binary (red) a deep V-shaped one; the non-transiting phenomena (grey) are stellar
variability that happens to look periodic.</em></p>

## Results

Test set: 1,569 TCEs on 987 stars never seen in training or tuning (351 planet candidates).

| Model | AUC (95% CI) | Avg. precision | Accuracy | Precision | Recall | Recall @ 90% prec. |
|---|---|---|---|---|---|---|
| AstroNet CNN (views), ensemble of 3 | 0.985 (0.981–0.990) | 0.942 | 0.952 | 0.871 | 0.920 | 0.875 |
| Random Forest (view features) | 0.958 (0.947–0.968) | 0.845 | 0.894 | 0.705 | 0.900 | 0.496 |
| Random Forest (Kepler pipeline features) | 0.969 (0.961–0.978) | 0.874 | 0.921 | 0.779 | 0.903 | 0.547 |
| *Shallue & Vanderburg 2018 (AstroNet)* | *0.988* | – | *0.960* | – | – | – |

<p align="center"><img src="results/figures/roc_pr.png" width="85%"></p>

- **The CNN matches the paper within error:** test AUC 0.985 with a 95% confidence interval
  of 0.981–0.990 (bootstrap over stars), against 0.988 for AstroNet. Accuracy is slightly
  lower (0.952 vs 0.960), and this uses an ensemble of 3 networks instead of 10.
- **Learning from the raw light-curve shape beats expert features.** The Random Forest on the
  Kepler pipeline's own fitted parameters reaches 0.969; with features computed from the
  same views the CNN sees, 0.958. The gap is largest where it matters for a survey: at 90%
  precision the CNN recovers 88% of the planets, the best RF 55%.
- **Eclipsing binaries are the hard case.** AUC is 0.997 for planets vs. non-transiting
  phenomena but 0.983 for planets vs. astrophysical false positives. The confident mistakes
  (`results/figures/errors_cnn.png`) are clean U-shaped transits with no secondary eclipse
  that are labelled AFP: from the light curve alone they look like planets, and are probably
  blended background binaries that only centroid data can reveal (not used here). The
  missed planets are very noisy signals or dips that are unusually wide for their period.
- **The two model families make different mistakes.** On 35 test TCEs only the RF is right,
  on 83 only the CNN; both fail on 41. That suggests an ensemble of both could help.
- Analysis per signal-to-noise, calibration and training curves: `notebooks/02_results.ipynb`.

## How it works

```
NASA Exoplanet Archive (TAP) ──► DR24 TCE table + labels (PC / AFP / NTP)
MAST archive ──► ~15 quarterly FITS per star ──► good cadences, cached as .npz
      │
      ▼  src/exoplanet/preprocess.py
  split at gaps ─► robust spline detrend (transit masked) ─► remove other planets' transits
      ─► phase-fold on the TCE period ─► median-bin into
         • global view: 2001 bins over the whole orbit
         • local view:   201 bins over ±4 transit durations
      ─► normalise (median 0, transit depth −1)
      │
      ▼  src/exoplanet/models/
  AstroNet CNN (global branch 5 conv blocks, local branch 2, 4×512 dense)
  vs Random Forest + Optuna on (a) Kepler pipeline features, (b) features from the views
```

Design decisions worth knowing about:

- **Split by star, not by TCE.** Multi-planet systems and eclipsing binaries produce several
  TCEs with almost identical light curves. Splitting TCEs at random would put siblings in
  train and test and inflate the score. Train/val/test (80/10/10) and the RF cross-validation
  folds are all grouped by `kepid`, and a test checks it.
- **Keep the secondary eclipse.** Removing the transits of *other* TCEs on the same star is
  needed for multi-planet systems, but in DR24 10,392 TCE pairs share a commensurate period
  (96% of them false positives): they are the primary and secondary eclipse of the same
  binary. Removing those would delete the strongest evidence against a planet, so they are
  kept (`preprocess.is_commensurate`). This bug was found by looking at the views
  (see the commit history).
- **Empty bins are filled with the baseline, not interpolated.** Linear interpolation across
  gaps drew straight ramps that do not exist in the data.
- **Direct MAST download + local cache.** Listing the archive directory is ~10× faster than
  `lightkurve.search_lightcurve`. Raw FITS are read in memory and only the good cadences
  are cached (~0.6 MB/star), so the preprocessing can be changed and re-run in minutes.
- **Augmentation by time reversal**, as in the paper: a transit played backwards is still a
  valid transit.
- **Odd/even depth test** (not in AstroNet). If the pipeline found half the true period of
  a binary, odd and even eclipses have different depths. Its significance in σ is an extra
  feature of the view-based Random Forest. Honest note: on a random sample no planet
  candidate exceeded 5σ, but only ~1% of AFPs did, because Kepler usually detects
  binaries at the right period (and reports the secondary as a separate TCE).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
make install          # numpy, astropy, scikit-learn, tensorflow, optuna, ...
make test             # 43 tests on synthetic light curves, no network needed
make data             # downloads ~55 GB of FITS from MAST (≈35 min), keeps a ~6 GB cache
make train            # 2 RFs (Optuna, ~5 min each) + CNN ensemble (~8 min on an RTX 3070, fp16)
make figures          # results/figures/*.png and results/summary.md
make notebooks        # re-executes the notebooks
```

`scripts/build_dataset.py --n-stars 1000` builds a random subset if you only want to try it.

## Repository layout

| Path | What |
|---|---|
| `src/exoplanet/catalog.py` | DR24 TCE table via TAP, labels, star-level splits |
| `src/exoplanet/lightcurves.py` | MAST download, FITS parsing, cache |
| `src/exoplanet/preprocess.py` | detrending, folding, binning, views |
| `src/exoplanet/dataset.py` | parallel, resumable dataset build |
| `src/exoplanet/features.py` | scalar features for the Random Forest baselines |
| `src/exoplanet/models/` | AstroNet (Keras) and RF + Optuna |
| `scripts/` | command-line entry points |
| `notebooks/01_from_light_curve_to_views.ipynb` | the preprocessing, step by step, on Kepler-90 |
| `notebooks/02_results.ipynb` | evaluation and error analysis |
| `tests/` | pytest suite (runs in CI on every push) |

## Limitations

- Labels are the 2016 Autovetter training set, not ground truth: some "PC" are false
  positives and vice versa. Part of the remaining error is label noise.
- Only the PDCSAP light curves and the two AstroNet views are used. Later work
  (e.g. ExoMiner, Valizadegan et al. 2022) adds centroid motion, odd/even transit depths and
  stellar parameters, which help precisely with the blended binaries this model confuses.
- The test set is one random 10% of stars; the confidence intervals in the results
  section come from bootstrapping that set, not from independent data.

## References

- C. J. Shallue & A. Vanderburg (2018), *Identifying Exoplanets with Deep Learning*, AJ 155, 94.
- J. L. Coughlin et al. (2016), *Planetary Candidates Observed by Kepler. VII. (DR24)*, ApJS 224, 12.
- Data: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) and
  [MAST](https://archive.stsci.edu/missions-and-data/kepler).

---

## Versión en español

### Qué es este proyecto

El telescopio espacial **Kepler** (NASA) observó unas 200.000 estrellas durante cuatro años,
midiendo su brillo cada 30 minutos. Cuando un planeta pasa por delante de su estrella, el
brillo baja muy poco (en el caso de la Tierra y el Sol, un 0,008 %) durante unas horas, una
vez por órbita. A eso se le llama **tránsito**.

El software de Kepler marcó cada bajada periódica de brillo como un posible planeta (un
*TCE*, Threshold Crossing Event). Pero la mayoría **no son planetas**:

- **Binarias eclipsantes**: dos estrellas que se eclipsan entre sí.
- **Estrellas de fondo** mezcladas con la estrella observada.
- **Variabilidad de la propia estrella** o ruido del instrumento.

Este proyecto entrena una **red neuronal convolucional (CNN)** que mira la curva de luz y
decide si la señal es un planeta o un impostor. Es una réplica, hecha desde cero, del
artículo de un investigador de Google y un astrónomo de la Universidad de Texas que en 2018 descubrió con este método dos planetas nuevos (Kepler-90i y Kepler-80g)
(Shallue y Vanderburg, *AstroNet*).

### Cómo funciona, paso a paso

1. **Datos.** Se descargan de la NASA las etiquetas de los 15.737 TCE revisados por expertos
   y las curvas de luz de sus 9.865 estrellas: planeta candidato (PC), falso positivo
   astrofísico (AFP) o fenómeno no transitorio (NTP).
2. **Quitar la tendencia.** El brillo de una estrella deriva lentamente (manchas, efectos
   térmicos del telescopio). Se ajusta un *spline* suave, ignorando los puntos del tránsito,
   y se divide la curva por él, de modo que el brillo normal queda en 1.
3. **Plegar en fase.** Un tránsito solo apenas se distingue del ruido. Si se superponen
   todos los tránsitos de los cuatro años (doblando la curva con el periodo de la órbita),
   la señal se suma y el ruido se promedia.
4. **Dos "vistas" de tamaño fijo**, que son la entrada de la red:
   - **vista global** (2001 puntos, la órbita entera): permite ver un eclipse secundario a
     mitad de órbita, la firma típica de una binaria;
   - **vista local** (201 puntos, zoom al tránsito): permite ver la forma. Un planeta da una
     "U" de fondo plano; una binaria rasante, una "V".
5. **Modelos.** Una CNN con dos ramas, una por vista, comparada con dos *Random Forest*
   ajustados con Optuna.

### Resultados

Se evalúan sobre 1.569 TCE de 987 estrellas que ningún modelo vio al entrenar:

| Modelo | AUC (intervalo 95 %) | Accuracy |
|---|---|---|
| CNN AstroNet (3 redes promediadas) | **0,985** (0,981–0,990) | 0,952 |
| Random Forest con los parámetros del pipeline de Kepler | 0,969 (0,961–0,978) | 0,921 |
| Random Forest con características de las vistas | 0,958 (0,947–0,968) | 0,894 |
| Artículo original (2018) | 0,988 | 0,960 |

El **AUC** mide lo bien que el modelo ordena los planetas por encima de los impostores: 1 es
perfecto y 0,5 es azar.

- **La CNN reproduce el artículo:** su AUC no se distingue estadísticamente del original.
- **Aprender de la forma de la curva supera a los parámetros calculados por expertos.**
  Exigiendo un 90 % de precisión, la CNN recupera el 88 % de los planetas y el mejor Random
  Forest, el 55 %.
- **El caso difícil son las binarias.** Los errores más seguros de la red son tránsitos que
  parecen de planeta, pero que con datos de centroides (no usados aquí) se ve que vienen de
  una estrella de fondo.

### Decisiones importantes

- **Separación por estrella.** Entrenamiento, validación y test se reparten por estrella, no
  por TCE. Si no, dos señales casi iguales de la misma estrella podrían caer una en
  entrenamiento y otra en test, e inflar el resultado.
- **No borrar el eclipse secundario.** Al quitar los tránsitos de otros planetas de la misma
  estrella, se borraba también el eclipse secundario de las binarias (que Kepler registra
  como otro TCE con el mismo periodo), justo la mejor prueba de que no es un planeta. El
  fallo se encontró mirando las gráficas y está corregido.
- **El test se usa una sola vez.** Los hiperparámetros se ajustan solo con validación.

### Limitaciones

- Las etiquetas son de 2016 y tienen errores; parte del error restante es ruido en ellas.
- Solo se usa la curva de luz. Trabajos posteriores (ExoMiner, 2022) añaden el movimiento del
  centroide y parámetros de la estrella, que ayudan con las binarias de fondo.

### Cómo ejecutarlo

Los comandos están en la sección [Reproduce](#reproduce). La primera vez se descargan unos
55 GB de la NASA (unos 35 minutos) y se guarda una caché de 6 GB; entrenar todo lleva unos
20 minutos con una GPU RTX 3070.
