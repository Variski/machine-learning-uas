"""Memuat, membersihkan, dan membagi data."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_raw(path=C.DATA_PATH) -> pd.DataFrame:
    """Membaca heart.csv apa adanya (918 baris x 12 kolom)."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Nilai 0 pada Cholesterol dan RestingBP mustahil secara klinis,
    sehingga diubah menjadi NaN (data hilang) untuk diimputasi di pipeline.

    Imputasi TIDAK dilakukan di sini, karena median harus dihitung dari
    data latih saja (di dalam pipeline) agar tidak terjadi kebocoran data.
    """
    df = df.copy()
    for col in ["Cholesterol", "RestingBP"]:
        df.loc[df[col] == 0, col] = np.nan
    return df


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


def split_xy(df: pd.DataFrame):
    X = df.drop(columns=C.TARGET)
    y = df[C.TARGET].astype(int)
    return X, y


def train_test(df: pd.DataFrame | None = None):
    """Split 80:20 stratifikasi dengan seed tetap -> 734 latih, 184 uji."""
    if df is None:
        df = load_clean()
    X, y = split_xy(df)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED
    )
    # Urutkan menurut nomor baris asli CSV. Urutan ini menentukan isi fold
    # StratifiedKFold, sehingga hasilnya identik dengan versi awal proyek
    # (yang menyimpan indeks latih/uji secara terurut).
    return Xtr.sort_index(), Xte.sort_index(), ytr.sort_index(), yte.sort_index()
