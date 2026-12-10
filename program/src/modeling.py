"""Tuning hyperparameter, prediksi out-of-fold, dan penyetelan threshold."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from . import config as C


def make_cv(seed: int = C.SEED) -> StratifiedKFold:
    """Fold yang SAMA dipakai untuk DT dan K-NN (perbandingan adil)."""
    return StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=seed)


def tune(pipeline, grid, X, y, cv=None) -> GridSearchCV:
    """Grid search 5-fold CV dengan PR-AUC (average precision)."""
    gs = GridSearchCV(
        pipeline, grid, scoring=C.TUNING_SCORING, cv=cv or make_cv(),
        n_jobs=-1, return_train_score=True, refit=True,
    )
    return gs.fit(X, y)


def oof_proba(pipeline, X, y, cv=None) -> np.ndarray:
    """Probabilitas out-of-fold: setiap sampel latih diprediksi oleh model
    yang TIDAK melihat sampel tersebut saat pelatihan."""
    return cross_val_predict(clone(pipeline), X, y, cv=cv or make_cv(),
                             method="predict_proba")[:, 1]


def threshold_table(y, proba, grid=C.THRESHOLD_GRID) -> pd.DataFrame:
    """Recall, precision, dan F2 untuk setiap kandidat threshold."""
    rows = []
    for t in grid:
        pred = (proba >= t).astype(int)
        rows.append({
            "threshold": t,
            "recall": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        })
    return pd.DataFrame(rows)


def select_threshold(y, proba, target=C.TARGET_RECALL, grid=C.THRESHOLD_GRID):
    """Pilih threshold TERBESAR yang masih memberi recall >= target
    (threshold terbesar -> false positive paling sedikit).
    Jika tidak ada yang mencapai target, pilih threshold dengan F2 tertinggi.

    Returns (threshold, tabel, aturan_yang_dipakai)
    """
    tab = threshold_table(y, proba, grid)
    ok = tab[tab["recall"] >= target]
    if len(ok):
        return float(ok["threshold"].max()), tab, "recall>=target"
    best = tab.loc[tab["f2"].idxmax(), "threshold"]
    return float(best), tab, "max F2 (fallback)"
