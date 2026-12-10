# Ringkasan Hasil Eksperimen

_Dibuat otomatis oleh `main.py`. Angka di sini adalah sumber angka untuk artikel._

## Data
- 918 pasien, 11 fitur, 508 sakit (55.3%); duplikat: 0
- Cholesterol = 0: 172 pasien; proporsi sakit 88.4% vs 47.7% pada lainnya
- RestingBP = 0: 1 pasien; laki-laki 79.0%; proporsi sakit laki-laki 63.2%, perempuan 25.9%
- Split: 734 latih / 184 uji (102 sakit, 82 normal); 20 fitur setelah one-hot

## Tuning hyperparameter (5-fold CV, PR-AUC)

| Model | Parameter terbaik | PR-AUC validasi | PR-AUC latih |
|---|---|---|---|
| Decision Tree | {'criterion': 'entropy', 'max_depth': 6, 'min_samples_leaf': 20} | 0.9062 ± 0.0267 | 0.9421 |
| K-NN | {'n_neighbors': 21, 'weights': 'distance'} | 0.9135 ± 0.0332 | 1.0000 |

Verifikasi K-NN buatan sendiri vs scikit-learn: semua prediksi identik = **True**, selisih probabilitas maks = 4.4e-16

## Threshold terpilih (dari out-of-fold data latih)

- Decision Tree: t = 0.41 (recall>=target); recall OOF 0.872 → 0.906, precision OOF 0.855 → 0.818; 56 nilai probabilitas unik
- K-NN: t = 0.46 (recall>=target); recall OOF 0.882 → 0.901, precision OOF 0.848 → 0.841; 612 nilai probabilitas unik

## Data uji (dibuka satu kali)

| Skenario | t | Recall | Precision | Specificity | F2 | Akurasi | ROC-AUC | PR-AUC | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 · DT · 0,50 | 0.50 | 0.873 | 0.824 | 0.768 | 0.862 | 0.826 | 0.904 | 0.905 | 89 | 13 | 19 | 63 |
| S2 · DT · disetel | 0.41 | 0.892 | 0.812 | 0.744 | 0.875 | 0.826 | 0.904 | 0.905 | 91 | 11 | 21 | 61 |
| S3 · K-NN · 0,50 | 0.50 | 0.912 | 0.912 | 0.890 | 0.912 | 0.902 | 0.937 | 0.933 | 93 | 9 | 9 | 73 |
| S4 · K-NN · disetel | 0.46 | 0.941 | 0.897 | 0.866 | 0.932 | 0.908 | 0.937 | 0.933 | 96 | 6 | 11 | 71 |

## Uji McNemar (eksak)

- S1 vs S2 (efek threshold DT): b = 2, c = 2, p = 1.000
- S3 vs S4 (efek threshold K-NN): b = 2, c = 3, p = 1.000
- S2 vs S4 (DT vs K-NN): b = 6, c = 21, p = 0.006

## Overfitting (PR-AUC)

- Decision Tree: latih 0.943 | validasi 0.906 | uji 0.905
- K-NN: latih 1.000 | validasi 0.913 | uji 0.933

## Analisis kesalahan
- FN S2 (DT) = 11, FN S4 (K-NN) = 6, terlewat oleh keduanya = 3
- Profil FN vs TP: lihat `tables/profil_fn_vs_tp_S2.csv`

## Bias jenis kelamin (data uji)

- S2 · DT · disetel · F: n = 38, sakit = 6, recall = 1.000, FN = 0
- S2 · DT · disetel · M: n = 146, sakit = 96, recall = 0.885, FN = 11
- S4 · K-NN · disetel · F: n = 38, sakit = 6, recall = 0.833, FN = 1
- S4 · K-NN · disetel · M: n = 146, sakit = 96, recall = 0.948, FN = 5

## Feature importance Decision Tree

- ST_Slope: 0.579
- ChestPainType: 0.180
- Oldpeak: 0.091
- MaxHR: 0.051
- Age: 0.039
- Sex: 0.028
- RestingBP: 0.017
- ExerciseAngina: 0.010
- Cholesterol: 0.006

## Eksperimen tambahan: indikator Cholesterol hilang (data uji, threshold disetel)

- Decision Tree + indikator data hilang: PR-AUC val 0.8985, t = 0.42, recall 0.833, precision 0.780, FN 17
- Decision Tree (utama): PR-AUC val 0.9062, t = 0.41, recall 0.892, precision 0.812, FN 11
- K-NN + indikator data hilang: PR-AUC val 0.9172, t = 0.46, recall 0.951, precision 0.898, FN 5
- K-NN (utama): PR-AUC val 0.9135, t = 0.46, recall 0.941, precision 0.897, FN 6

## Eksperimen PCA pada K-NN

- 2: PR-AUC 0.8398 ± 0.0203, waktu 0.10 s
- 3: PR-AUC 0.8743 ± 0.0276, waktu 0.12 s
- 5: PR-AUC 0.8895 ± 0.0292, waktu 0.13 s
- 8: PR-AUC 0.9119 ± 0.0317, waktu 0.09 s
- 10: PR-AUC 0.9037 ± 0.0432, waktu 0.09 s
- 12: PR-AUC 0.9008 ± 0.0413, waktu 0.09 s
- 15: PR-AUC 0.9135 ± 0.0332, waktu 0.09 s
- 20: PR-AUC 0.9135 ± 0.0332, waktu 0.09 s
- tanpa PCA (20): PR-AUC 0.9135 ± 0.0332, waktu 0.09 s

## Repeated stratified 5×5 CV (rata-rata ± std, 25 fold)

| Model | Threshold | t | Recall | Precision | Specificity | F2 | Akurasi | PR-AUC | FN |
|---|---|---|---|---|---|---|---|---|---|
| Decision Tree | 0,50 | 0.5 ± 0.0 | 0.877 ± 0.029 | 0.833 ± 0.029 | 0.78 ± 0.048 | 0.867 ± 0.021 | 0.834 ± 0.02 | 0.892 ± 0.033 | 12.52 ± 2.931 |
| Decision Tree | disetel | 0.41 ± 0.061 | 0.911 ± 0.03 | 0.807 ± 0.03 | 0.727 ± 0.055 | 0.888 ± 0.023 | 0.829 ± 0.025 | 0.892 ± 0.033 | 9.0 ± 3.041 |
| K-NN | 0,50 | 0.5 ± 0.0 | 0.891 ± 0.033 | 0.858 ± 0.026 | 0.817 ± 0.04 | 0.884 ± 0.026 | 0.858 ± 0.023 | 0.912 ± 0.026 | 11.12 ± 3.407 |
| K-NN | disetel | 0.472 ± 0.021 | 0.903 ± 0.036 | 0.851 ± 0.027 | 0.803 ± 0.043 | 0.892 ± 0.028 | 0.858 ± 0.022 | 0.912 ± 0.026 | 9.88 ± 3.678 |

Persentase fold yang mencapai recall ≥ 0,90 (threshold disetel): {'Decision Tree': 0.68, 'K-NN': 0.6}

## Bias jenis kelamin (gabungan 25 fold)

- Decision Tree · 0,50 · F: n = 965, sakit = 250, recall = 0.804, precision = 0.560
- Decision Tree · 0,50 · M: n = 3625, sakit = 2290, recall = 0.885, precision = 0.874
- Decision Tree · disetel · F: n = 965, sakit = 250, recall = 0.840, precision = 0.521
- Decision Tree · disetel · M: n = 3625, sakit = 2290, recall = 0.919, precision = 0.852
- K-NN · 0,50 · F: n = 965, sakit = 250, recall = 0.768, precision = 0.676
- K-NN · 0,50 · M: n = 3625, sakit = 2290, recall = 0.904, precision = 0.879
- K-NN · disetel · F: n = 965, sakit = 250, recall = 0.792, precision = 0.664
- K-NN · disetel · M: n = 3625, sakit = 2290, recall = 0.915, precision = 0.874
