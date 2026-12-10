"""Analisis lanjutan (Tahap 4): stabilitas, overfitting, kesalahan, bias,
interpretasi, serta eksperimen tambahan (indikator data hilang & PCA)."""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import export_text

from . import config as C
from .evaluation import evaluate
from .modeling import make_cv, oof_proba, select_threshold


# --------------------------------------------------------------- stabilitas
def repeated_cv(pipes: dict, X, y, n_repeats=5, seed=C.SEED):
    """Repeated stratified 5x5 CV pada seluruh data.

    Pada setiap fold luar: threshold dipilih ulang dari prediksi out-of-fold
    bagian latih (fold dalam), lalu model diuji pada bagian uji fold luar.
    Hyperparameter memakai hasil tuning utama.

    Returns (tabel per fold, prediksi terkumpul untuk analisis per subgrup)
    """
    rskf = RepeatedStratifiedKFold(n_splits=C.N_FOLDS, n_repeats=n_repeats, random_state=seed)
    rows, pooled = [], []
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        for name, pipe in pipes.items():
            oof = oof_proba(pipe, Xtr, ytr, cv=make_cv(seed + i))
            t, _, _ = select_threshold(ytr, oof)
            model = clone(pipe).fit(Xtr, ytr)
            p = model.predict_proba(Xte)[:, 1]
            for label, th in (("0,50", 0.5), ("disetel", t)):
                m = evaluate(yte, p, th)
                rows.append({"fold": i, "model": name, "threshold_mode": label, **m})
                pooled.append(pd.DataFrame({
                    "fold": i, "model": name, "threshold_mode": label,
                    "y": yte.values, "pred": (p >= th).astype(int),
                    "Sex": Xte["Sex"].values,
                }))
    return pd.DataFrame(rows), pd.concat(pooled, ignore_index=True)


def summarize_repeated(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["threshold", "recall", "precision", "specificity", "f2", "accuracy", "pr_auc", "FN"]
    g = df.groupby(["model", "threshold_mode"])[metrics]
    out = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    return out.reset_index()


# -------------------------------------------------------------- overfitting
def complexity_curve(pipe, param, values, X, y, fixed=None):
    """Skor PR-AUC latih vs validasi (5-fold CV) untuk berbagai nilai parameter."""
    rows = []
    for v in values:
        p = clone(pipe).set_params(**{param: v, **(fixed or {})})
        r = cross_validate(p, X, y, cv=make_cv(), scoring=C.TUNING_SCORING,
                           return_train_score=True, n_jobs=-1)
        rows.append({"nilai": v, "latih": r["train_score"].mean(),
                     "validasi": r["test_score"].mean(), "validasi_std": r["test_score"].std()})
    return pd.DataFrame(rows)


# --------------------------------------------------------- analisis kesalahan
def error_profile(X_test, y_test, pred, raw_test):
    """Membandingkan pasien sakit yang terlewat (FN) dengan yang tertangkap (TP).
    raw_test = data uji SEBELUM 0 diubah ke NaN (untuk menghitung kolesterol = 0)."""
    y = np.asarray(y_test)
    sick = y == 1
    fn = sick & (pred == 0)
    tp = sick & (pred == 1)
    rows = []
    for col in C.NUMERIC:
        rows.append({"fitur": col, "FN (terlewat)": X_test.loc[fn, col].mean(),
                     "TP (tertangkap)": X_test.loc[tp, col].mean(), "satuan": "rata-rata"})
    rows.append({"fitur": "Cholesterol = 0 (hilang)",
                 "FN (terlewat)": (raw_test.loc[fn, "Cholesterol"] == 0).mean(),
                 "TP (tertangkap)": (raw_test.loc[tp, "Cholesterol"] == 0).mean(), "satuan": "proporsi"})
    checks = [("Sex", "F"), ("ChestPainType", "ASY"), ("ExerciseAngina", "Y"),
              ("ST_Slope", "Flat"), ("ST_Slope", "Up"), ("FastingBS", 1)]
    for col, val in checks:
        rows.append({"fitur": f"{col} = {val}",
                     "FN (terlewat)": (X_test.loc[fn, col] == val).mean(),
                     "TP (tertangkap)": (X_test.loc[tp, col] == val).mean(), "satuan": "proporsi"})
    return pd.DataFrame(rows), int(fn.sum()), int(tp.sum())


def fn_cases(X_test, y_test, proba, pred):
    y = np.asarray(y_test)
    mask = (y == 1) & (pred == 0)
    out = X_test.loc[mask].copy()
    out.insert(0, "probabilitas", np.round(proba[mask], 3))
    return out.sort_values("probabilitas", ascending=False)


# --------------------------------------------------------------------- bias
def group_metrics(y, pred, group) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "pred": np.asarray(pred), "g": np.asarray(group)})
    rows = []
    for g, d in df.groupby("g"):
        rows.append({"kelompok": g, "n": len(d), "n_sakit": int(d.y.sum()),
                     "recall": recall_score(d.y, d.pred, zero_division=0),
                     "precision": precision_score(d.y, d.pred, zero_division=0),
                     "FN": int(((d.y == 1) & (d.pred == 0)).sum())})
    return pd.DataFrame(rows)


def pooled_group_metrics(pooled: pd.DataFrame) -> pd.DataFrame:
    """Recall per jenis kelamin dari seluruh 25 fold repeated CV (sampel lebih besar)."""
    out = []
    for (m, mode), d in pooled.groupby(["model", "threshold_mode"]):
        g = group_metrics(d.y, d.pred, d.Sex)
        g.insert(0, "threshold_mode", mode)
        g.insert(0, "model", m)
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------- interpretasi
def tree_rules(fitted_pipe) -> str:
    names = list(fitted_pipe.named_steps["prep"].get_feature_names_out())
    return export_text(fitted_pipe.named_steps["model"], feature_names=names, show_weights=True)


def feature_importance(fitted_pipe) -> pd.DataFrame:
    names = fitted_pipe.named_steps["prep"].get_feature_names_out()
    imp = fitted_pipe.named_steps["model"].feature_importances_
    df = pd.DataFrame({"fitur_onehot": names, "importance": imp})
    # gabungkan kolom one-hot kembali ke fitur aslinya
    def base(n):
        for c in C.CATEGORICAL:
            if n.startswith(c + "_"):
                return c
        return n.replace("missingindicator_", "") + (" (indikator hilang)" if n.startswith("missingindicator_") else "")
    df["fitur"] = df["fitur_onehot"].map(base)
    agg = df.groupby("fitur")["importance"].sum().sort_values(ascending=False).reset_index()
    return agg, df.sort_values("importance", ascending=False)


# ------------------------------------------------------ dimensionality reduction
def pca_experiment(knn_pipe, X, y, components=(2, 3, 5, 8, 10, 12, 15, 20)):
    """K-NN dengan PCA setelah standardisasi: PR-AUC CV dan waktu komputasi."""
    rows = []
    for n in list(components) + [None]:
        steps = [("prep", clone(knn_pipe.named_steps["prep"]))]
        if n is not None:
            steps.append(("pca", PCA(n_components=n, random_state=C.SEED)))
        steps.append(("model", clone(knn_pipe.named_steps["model"])))
        p = Pipeline(steps)
        t0 = time.perf_counter()
        r = cross_validate(p, X, y, cv=make_cv(), scoring=C.TUNING_SCORING, n_jobs=1)
        dt = time.perf_counter() - t0
        var = None
        if n is not None:
            fitted = clone(p).fit(X, y)
            var = float(fitted.named_steps["pca"].explained_variance_ratio_.sum())
        rows.append({"komponen": n if n else "tanpa PCA (20)", "varians_dijelaskan": var,
                     "pr_auc_cv": r["test_score"].mean(), "pr_auc_std": r["test_score"].std(),
                     "waktu_cv_detik": dt})
    return pd.DataFrame(rows)
