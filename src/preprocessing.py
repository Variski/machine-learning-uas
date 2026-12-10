"""Pipeline pra-pemrosesan + model.

Pra-pemrosesan ditempatkan DI DALAM Pipeline sehingga di-fit ulang pada
setiap fold latih (median/modus/mean/std hanya dihitung dari data latih).
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .knn_scratch import KNNScratch


def make_preprocessor(scale: bool, add_missing_indicator: bool = False) -> ColumnTransformer:
    """scale=False untuk Decision Tree (tidak sensitif skala),
    scale=True untuk K-NN (berbasis jarak, wajib dinormalisasi).

    add_missing_indicator=True menambah kolom biner penanda data hilang
    (dipakai hanya pada eksperimen tambahan chol_missing).
    """
    num_steps = [("impute", SimpleImputer(strategy="median",
                                          add_indicator=add_missing_indicator))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), C.NUMERIC),
            ("bin", SimpleImputer(strategy="most_frequent"), C.BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), C.CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def make_dt_pipeline(add_missing_indicator: bool = False, **params) -> Pipeline:
    return Pipeline([
        ("prep", make_preprocessor(scale=False, add_missing_indicator=add_missing_indicator)),
        ("model", DecisionTreeClassifier(random_state=C.SEED, **params)),
    ])


def make_knn_pipeline(add_missing_indicator: bool = False, **params) -> Pipeline:
    return Pipeline([
        ("prep", make_preprocessor(scale=True, add_missing_indicator=add_missing_indicator)),
        ("model", KNNScratch(**params)),
    ])
