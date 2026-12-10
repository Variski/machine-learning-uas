"""Eksplorasi data: ringkasan, nilai mustahil, dan kekuatan asosiasi fitur."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

from . import config as C


def cramers_v(x, y) -> float:
    """Cramér's V (bias-corrected tidak dipakai, sesuai definisi dasar)."""
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k)))


def rank_biserial(x, y) -> float:
    """Ukuran efek rank-biserial dari uji Mann-Whitney (nilai mutlak)."""
    a, b = x[y == 1].dropna(), x[y == 0].dropna()
    u = mannwhitneyu(a, b).statistic
    return float(abs(2 * u / (len(a) * len(b)) - 1))


def summary(raw: pd.DataFrame) -> dict:
    y = raw[C.TARGET]
    chol0 = raw["Cholesterol"] == 0
    return {
        "n_pasien": len(raw),
        "n_fitur": raw.shape[1] - 1,
        "n_sakit": int(y.sum()),
        "pct_sakit": float(y.mean()),
        "n_duplikat": int(raw.duplicated().sum()),
        "n_missing_asli": int(raw.isna().sum().sum()),
        "cholesterol_nol": int(chol0.sum()),
        "restingbp_nol": int((raw["RestingBP"] == 0).sum()),
        "pct_sakit_chol_nol": float(y[chol0].mean()),
        "pct_sakit_chol_ada": float(y[~chol0].mean()),
        "pct_laki": float((raw["Sex"] == "M").mean()),
        "pct_sakit_laki": float(y[raw["Sex"] == "M"].mean()),
        "pct_sakit_perempuan": float(y[raw["Sex"] == "F"].mean()),
    }


def association_table(df: pd.DataFrame) -> pd.DataFrame:
    """Kekuatan hubungan setiap fitur dengan target, diurutkan menurun.
    df sebaiknya data yang sudah dibersihkan (0 -> NaN)."""
    y = df[C.TARGET]
    rows = []
    for col in C.CATEGORICAL + C.BINARY:
        rows.append({"fitur": col, "jenis": "kategorikal/biner",
                     "ukuran": "Cramér's V", "nilai": cramers_v(df[col], y)})
    for col in C.NUMERIC:
        rows.append({"fitur": col, "jenis": "numerik",
                     "ukuran": "rank-biserial |r|", "nilai": rank_biserial(df[col], y)})
    return pd.DataFrame(rows).sort_values("nilai", ascending=False).reset_index(drop=True)
