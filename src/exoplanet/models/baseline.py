"""Random Forest baseline, hyper-parameters tuned with Optuna.

Cross-validation folds are grouped by star (``GroupKFold``) for the same reason the
train/val/test split is: TCEs of one star must not be on both sides of a fold.
"""

from __future__ import annotations

import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score


def tune_random_forest(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, n_trials: int = 40, seed: int = 0
) -> tuple[RandomForestClassifier, dict]:
    """Search RF hyper-parameters maximising grouped 3-fold CV AUC, then refit on all data."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, None]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
        model = RandomForestClassifier(**params, n_jobs=-1, random_state=seed)
        cv = GroupKFold(n_splits=3)
        return float(cross_val_score(model, x, y, groups=groups, cv=cv, scoring="roc_auc").mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = RandomForestClassifier(**study.best_params, n_jobs=-1, random_state=seed).fit(x, y)
    return best, {"cv_auc": study.best_value, **study.best_params}
