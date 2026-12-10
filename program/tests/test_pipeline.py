"""Pengujian otomatis. Jalankan dengan:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C, data, modeling as M, preprocessing as P  # noqa: E402
from src.evaluation import evaluate, mcnemar  # noqa: E402
from src.knn_scratch import KNNScratch  # noqa: E402


@pytest.fixture(scope="module")
def split():
    return data.train_test()


def test_dataset_sesuai_artikel():
    raw = data.load_raw()
    assert raw.shape == (918, 12)
    assert raw[C.TARGET].sum() == 508
    assert (raw.Cholesterol == 0).sum() == 172
    assert (raw.RestingBP == 0).sum() == 1


def test_split_stratifikasi(split):
    Xtr, Xte, ytr, yte = split
    assert (len(Xtr), len(Xte)) == (734, 184)
    assert yte.sum() == 102
    assert abs(ytr.mean() - yte.mean()) < 0.01


def test_jumlah_fitur_20(split):
    Xtr = split[0]
    assert P.make_preprocessor(scale=False).fit(Xtr).transform(Xtr).shape[1] == 20


def test_tidak_ada_kebocoran_imputasi(split):
    """Median imputasi harus berasal dari data latih saja."""
    Xtr, Xte, _, _ = split
    prep = P.make_preprocessor(scale=False).fit(Xtr)
    med = prep.named_transformers_["num"].named_steps["impute"].statistics_
    assert np.allclose(med, Xtr[C.NUMERIC].median().values)


@pytest.mark.parametrize("k", [1, 3, 5, 15, 31])
@pytest.mark.parametrize("w", ["uniform", "distance"])
def test_knn_scratch_identik_sklearn(split, k, w):
    Xtr, Xte, ytr, _ = split
    prep = P.make_preprocessor(scale=True).fit(Xtr)
    A, B = prep.transform(Xtr), prep.transform(Xte)
    ours = KNNScratch(k, w).fit(A, ytr)
    ref = KNeighborsClassifier(k, weights=w, algorithm="brute").fit(A, ytr)
    assert (ours.predict(B) == ref.predict(B)).all()
    assert np.abs(ours.predict_proba(B) - ref.predict_proba(B)).max() < 1e-9


def test_knn_jarak_nol_distance():
    X = np.array([[0.0], [0.0], [1.0]])
    y = np.array([1, 0, 0])
    p = KNNScratch(3, "distance").fit(X, y).predict_proba(np.array([[0.0]]))
    assert np.allclose(p, [[0.5, 0.5]])  # hanya dua titik berjarak 0 yang dihitung


def test_select_threshold_memilih_terbesar():
    y = np.array([1, 1, 1, 1, 0, 0])
    proba = np.array([0.9, 0.8, 0.7, 0.3, 0.6, 0.1])
    t, tab, rule = M.select_threshold(y, proba, target=0.75)
    assert rule == "recall>=target"
    assert t == 0.7  # t terbesar dengan recall >= 0,75 (3 dari 4)
    assert tab.loc[tab.threshold == t, "recall"].iloc[0] >= 0.75


def test_select_threshold_fallback_f2():
    y = np.array([1, 0])
    proba = np.array([0.0, 0.5])
    _, _, rule = M.select_threshold(y, proba, target=0.9, grid=[0.6, 0.7])
    assert rule == "max F2 (fallback)"


def test_evaluate_dan_mcnemar():
    y = np.array([1, 1, 0, 0])
    m = evaluate(y, np.array([0.9, 0.2, 0.1, 0.8]), 0.5)
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (1, 1, 1, 1)
    r = mcnemar(y, np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1]))
    assert r["b_A_benar_B_salah"] == 4 and r["c_A_salah_B_benar"] == 0


def test_hasil_sama_dengan_versi_awal(split):
    """Fold harus identik dengan versi awal proyek -> parameter & threshold sama dengan draf artikel."""
    Xtr, _, ytr, _ = split
    gs = M.tune(P.make_dt_pipeline(), C.DT_GRID, Xtr, ytr)
    assert gs.best_params_ == {"model__criterion": "entropy", "model__max_depth": 6, "model__min_samples_leaf": 20}
    t, _, _ = M.select_threshold(ytr, M.oof_proba(gs.best_estimator_, Xtr, ytr))
    assert t == 0.41
