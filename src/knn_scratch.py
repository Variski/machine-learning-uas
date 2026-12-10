"""K-Nearest Neighbors yang diimplementasikan tanpa pustaka ML siap pakai.

Hanya memakai NumPy. Kelas ini mewarisi BaseEstimator/ClassifierMixin dari
scikit-learn HANYA supaya bisa dipasang di Pipeline dan GridSearchCV; seluruh
perhitungan (jarak, pencarian tetangga, probabilitas, keputusan kelas)
ditulis sendiri di bawah ini.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class KNNScratch(ClassifierMixin, BaseEstimator):
    """K-NN dengan jarak Euclidean.

    Parameters
    ----------
    n_neighbors : int
        Jumlah tetangga terdekat k.
    weights : {"uniform", "distance"}
        uniform  -> setiap tetangga bernilai 1 suara.
        distance -> suara tetangga dibobot 1/jarak (tetangga dekat lebih kuat).
    """

    def __init__(self, n_neighbors=5, weights="uniform"):
        self.n_neighbors = n_neighbors
        self.weights = weights

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        # K-NN adalah lazy learner: "pelatihan" hanya menyimpan data latih.
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights harus 'uniform' atau 'distance'")
        if not 1 <= self.n_neighbors <= len(X):
            raise ValueError("n_neighbors harus di antara 1 dan jumlah data latih")
        self.classes_, self._y_index = np.unique(y, return_inverse=True)
        self._X = X
        self.n_features_in_ = X.shape[1]
        return self

    # ----------------------------------------------------------- neighbors
    def kneighbors(self, X):
        """Mengembalikan (jarak, indeks) k tetangga terdekat untuk tiap baris X.

        Jarak Euclidean dihitung secara vektor:
            ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        """
        X = np.asarray(X, dtype=float)
        sq = (
            np.sum(X**2, axis=1)[:, None]
            + np.sum(self._X**2, axis=1)[None, :]
            - 2.0 * X @ self._X.T
        )
        dist = np.sqrt(np.maximum(sq, 0.0))  # buang nilai negatif kecil akibat pembulatan
        k = self.n_neighbors
        # argsort stabil: jika jarak sama, indeks data latih yang lebih kecil didahulukan
        idx = np.argsort(dist, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(dist, idx, axis=1), idx

    # --------------------------------------------------------- probability
    def predict_proba(self, X):
        dist, idx = self.kneighbors(X)
        neighbor_class = self._y_index[idx]
        if self.weights == "uniform":
            w = np.ones_like(dist)
        else:  # bobot 1/jarak
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            zero = dist == 0
            rows = zero.any(axis=1)
            # Jika ada tetangga berjarak 0 (titik identik), hanya tetangga itu yang dihitung
            w[rows] = zero[rows].astype(float)
        proba = np.zeros((len(dist), len(self.classes_)))
        for c in range(len(self.classes_)):
            proba[:, c] = np.sum(w * (neighbor_class == c), axis=1)
        return proba / proba.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------ predict
    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
