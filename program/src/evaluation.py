"""Metrik evaluasi dan uji statistik."""
import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    fbeta_score, precision_score, recall_score, roc_auc_score,
)


def evaluate(y, proba, threshold) -> dict:
    """Seluruh metrik pada satu threshold (kelas positif = sakit jantung)."""
    y = np.asarray(y)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
    }


def mcnemar(y, pred_a, pred_b) -> dict:
    """Uji McNemar untuk dua model pada data uji yang sama.

    b = kasus yang benar oleh A tetapi salah oleh B
    c = kasus yang salah oleh A tetapi benar oleh B
    Karena b + c kecil, dipakai uji eksak (binomial) sebagai hasil utama;
    versi chi-square dengan koreksi kontinuitas disertakan sebagai pembanding.
    """
    y = np.asarray(y)
    ca, cb = (pred_a == y), (pred_b == y)
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    n = b + c
    p_exact = binomtest(min(b, c), n, 0.5).pvalue if n else 1.0
    stat = (abs(b - c) - 1) ** 2 / n if n else 0.0
    return {"b_A_benar_B_salah": b, "c_A_salah_B_benar": c,
            "p_exact": float(p_exact), "chi2_cc": float(stat),
            "p_chi2_cc": float(chi2.sf(stat, 1)) if n else 1.0}
