"""Konfigurasi global eksperimen.

Semua angka yang memengaruhi hasil (seed, rasio split, target recall, grid
hyperparameter) dikumpulkan di sini supaya mudah diperiksa dan diubah.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "heart.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"

SEED = 42            # random seed tetap -> hasil dapat diulang
TEST_SIZE = 0.20     # split 80:20 stratifikasi
N_FOLDS = 5          # 5-fold stratified cross-validation
TARGET_RECALL = 0.90 # target recall untuk penyetelan threshold
THRESHOLD_GRID = [round(t / 100, 2) for t in range(1, 100)]  # 0,01 ... 0,99

TARGET = "HeartDisease"
NUMERIC = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
BINARY = ["FastingBS"]
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

# Ruang hyperparameter (Tabel 3 artikel)
DT_GRID = {
    "model__max_depth": [3, 4, 5, 6, 7, 8],
    "model__min_samples_leaf": [5, 10, 20],
    "model__criterion": ["gini", "entropy"],
}  # 6 x 3 x 2 = 36 kombinasi
KNN_GRID = {
    "model__n_neighbors": list(range(3, 32, 2)),
    "model__weights": ["uniform", "distance"],
}  # 15 x 2 = 30 kombinasi
TUNING_SCORING = "average_precision"  # PR-AUC, tidak bergantung threshold
