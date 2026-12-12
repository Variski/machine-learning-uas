# Rancangan Eksperimen

**Judul:** Prediksi Risiko Penyakit Jantung Menggunakan Decision Tree dengan Penyetelan Threshold Berorientasi Recall
**Mata kuliah:** Machine Learning — Final Project (Topik b: Prediksi Risiko Penyakit dari Data Klinis Tabular)
**Penanggung jawab:** Defina Aulia Salsabila (23081010280) — Perancang Eksperimen & Pengelola Data
**Status:** Final (dipakai pada program di `program/` dan artikel)

> Semua angka di dokumen ini sama dengan `program/src/config.py`. Nama variabel config ditulis dalam tanda `[...]`.

---

## 1. Latar Belakang dan Rumusan Masalah

Penyakit kardiovaskular adalah penyebab kematian utama di dunia. Skrining dari data klinis rutin membantu tenaga kesehatan memprioritaskan pasien yang perlu pemeriksaan lanjutan. Dalam skrining, **false negative** (pasien berisiko diprediksi aman) jauh lebih merugikan daripada false positive, karena pasien bisa terlambat ditangani. Namun, banyak penelitian klasifikasi penyakit jantung hanya melaporkan akurasi pada threshold keputusan bawaan 0,5.

**Rumusan masalah:**
1. Bagaimana kinerja Decision Tree dalam memprediksi risiko penyakit jantung pada data klinis tabular?
2. Seberapa besar kenaikan recall dari penyetelan threshold dibandingkan threshold 0,5, dan berapa penurunan precision sebagai konsekuensinya?
3. Bagaimana kinerja Decision Tree dengan threshold disetel dibandingkan K-NN pada protokol pengujian yang sama?

**Tujuan:** membangun model skrining risiko penyakit jantung yang memprioritaskan recall, dengan trade-off yang terukur dan aturan keputusan yang dapat dijelaskan.

**Unsur inovasi:** threshold dipilih secara sistematis dari probabilitas *out-of-fold* data latih untuk mencapai target recall, lalu diterapkan dan dibandingkan secara adil pada Decision Tree dan K-NN (yang diimplementasikan tanpa pustaka), disertai analisis trade-off, kesalahan, dan bias.

---

## 2. Dataset

Dokumentasi lengkap ada di [`dataset.md`](dataset.md).

| Item | Nilai |
|---|---|
| Nama | Heart Failure Prediction Dataset (fedesoriano, Kaggle, 2021) |
| Jumlah sampel | 918 pasien, tanpa duplikat |
| Fitur | 11: 5 numerik, 1 biner, 5 kategorikal |
| Target | `HeartDisease` (1 = penyakit jantung, 0 = normal) `[TARGET]` |
| Distribusi kelas | 508 sakit (55,3%) : 410 normal (44,7%) |
| Lokasi file | `program/data/heart.csv` `[DATA_PATH]` |

| Kelompok | Fitur | Config |
|---|---|---|
| Numerik | Age, RestingBP, Cholesterol, MaxHR, Oldpeak | `[NUMERIC]` |
| Biner | FastingBS | `[BINARY]` |
| Kategorikal | Sex, ChestPainType, RestingECG, ExerciseAngina, ST_Slope | `[CATEGORICAL]` |

---

## 3. Alur Tahapan Machine Learning

```
Data mentah (heart.csv, 918 × 12)
   │
   ▼
Validasi & pembersihan: nilai 0 mustahil (Cholesterol, RestingBP) → data hilang (NaN)
   │
   ▼
Split hold-out stratifikasi 80:20 (seed 42) ───────────────────────┐
   │                                                               │
   ▼ Data latih: 734                                               │ Data uji: 184
5-fold Stratified CV (fold tetap, sama untuk semua model)          │ (dikunci)
   │                                                               │
   ▼                                                               │
Pipeline: imputasi median/modus → one-hot → (StandardScaler K-NN)  │
   │                                                               │
   ▼                                                               │
Grid search hyperparameter (skor: PR-AUC)                          │
   │                                                               │
   ▼                                                               │
Probabilitas out-of-fold → pilih threshold (recall ≥ 0,90)         │
   │                                                               │
   ▼                                                               ▼
Latih ulang model terbaik di seluruh data latih ──────► Prediksi data uji SATU KALI (S1–S4)
                                                                   │
                                                                   ▼
            Metrik, McNemar, repeated CV, overfitting, analisis kesalahan & bias
```

Diagram ini menjadi dasar Gbr. 1 di artikel.

---

## 4. Pembersihan dan Pra-pemrosesan Data

### 4.1 Pembersihan (`program/src/data.py`)

| Langkah | Keputusan | Alasan |
|---|---|---|
| Duplikat | Diperiksa: 0 duplikat | Tidak ada sampel yang sama di data latih dan uji |
| Nilai 0 mustahil | `Cholesterol = 0` (172 pasien) dan `RestingBP = 0` (1 pasien) → NaN | Tekanan darah dan kolesterol tidak mungkin 0; nilai ini adalah data hilang yang dikodekan sebagai 0 |
| Outlier | **Tidak dihapus** | Nilai ekstrem lain masih masuk akal secara klinis; Decision Tree tahan outlier |
| Oldpeak negatif | Dipertahankan (13 pasien) | Depresi segmen ST negatif adalah nilai yang sah |
| Indikator data hilang | Tidak ditambahkan pada model utama `add_missing_indicator=False` | Diuji terpisah sebagai eksperimen tambahan (bagian 9) |

### 4.2 Pra-pemrosesan (di dalam `Pipeline`, `program/src/preprocessing.py`)

| Jenis fitur | Decision Tree | K-NN |
|---|---|---|
| Numerik | Imputasi median | Imputasi median → StandardScaler |
| Biner | Imputasi modus | Imputasi modus |
| Kategorikal | One-hot (`handle_unknown="ignore"`) | One-hot |

Hasilnya 20 fitur. Pra-pemrosesan dibungkus dalam `Pipeline` + `ColumnTransformer`, sehingga median, modus, mean, dan std hanya dihitung dari fold latih. **Ini mencegah kebocoran data.**

### 4.3 Catatan: data hilang yang tidak acak

Proporsi penyakit jantung pada pasien dengan `Cholesterol = 0` adalah **88,4%**, dibandingkan 47,7% pada pasien lain. Data hilang ini kemungkinan berkaitan dengan asal data (gabungan beberapa rumah sakit), bukan acak. Model utama memakai imputasi median tanpa indikator, dan pengaruhnya diuji sebagai analisis sensitivitas serta dibahas sebagai keterbatasan.

---

## 5. Skema Pembagian Data dan Validasi Silang

| Item | Nilai | Config |
|---|---|---|
| Random seed | 42 | `[SEED]` |
| Hold-out | 80% latih : 20% uji, stratifikasi berdasarkan target | `[TEST_SIZE]` |
| Validasi silang (tuning + threshold) | 5-fold Stratified K-Fold pada data latih, fold sama untuk semua model | `[N_FOLDS]` |
| Uji stabilitas | Repeated Stratified K-Fold 5 × 5 pada seluruh data | — |

Setelah split, data latih diurutkan menurut nomor baris asli CSV sebelum fold dibentuk, sehingga isi fold selalu sama setiap kali program dijalankan.

**Aturan yang tidak boleh dilanggar:**
- Data uji **hanya dipakai satu kali**, setelah hyperparameter dan threshold ditetapkan.
- Decision Tree dan K-NN memakai split, fold, dan pra-pemrosesan yang **identik**.

---

## 6. Metode

### 6.1 Metode utama: Decision Tree (CART)

`sklearn.tree.DecisionTreeClassifier`, dipilih karena termasuk materi kuliah, **dapat diinterpretasikan** (aturannya bisa diperiksa tenaga kesehatan), tahan outlier, dan tidak memerlukan scaling.

| Parameter | Nilai yang diuji `[DT_GRID]` |
|---|---|
| `max_depth` | 3, 4, 5, 6, 7, 8 |
| `min_samples_leaf` | 5, 10, 20 |
| `criterion` | gini, entropy |

36 kombinasi. Kedalaman dibatasi agar probabilitas daun bervariasi; pohon yang terlalu dalam menghasilkan probabilitas 0/1 sehingga threshold tidak bisa disetel.

### 6.2 Metode pembanding: K-Nearest Neighbors

Diimplementasikan **tanpa pustaka ML** (`program/src/knn_scratch.py`: jarak Euclidean, pemilihan k tetangga, probabilitas berbobot) dan diverifikasi identik dengan `KNeighborsClassifier`. Dipilih karena termasuk materi kuliah, prinsipnya berbeda (berbasis jarak, *lazy learner*), dan umum dipakai sebagai pembanding pada penelitian penyakit jantung.

| Parameter | Nilai yang diuji `[KNN_GRID]` |
|---|---|
| `n_neighbors` | 3, 5, …, 31 (ganjil) |
| `weights` | uniform, distance |

30 kombinasi.

### 6.3 Pemilihan hyperparameter

Grid search dengan 5-fold CV memakai **PR-AUC** `[TUNING_SCORING = "average_precision"]`, karena tidak bergantung pada threshold dan berfokus pada kelas positif.

---

## 7. Penyetelan Threshold (Inti Inovasi)

1. Hitung probabilitas *out-of-fold* untuk setiap data latih (model 5-fold, tiap pasien diprediksi oleh model yang tidak melihatnya).
2. Untuk setiap kandidat t = 0,01; 0,02; …; 0,99 `[THRESHOLD_GRID]`, hitung recall dan precision.
3. Pilih **t terbesar** dengan recall ≥ **0,90** `[TARGET_RECALL]` (t terbesar = false positive paling sedikit).
4. Jika tidak ada t yang mencapai target, pilih t dengan F2 tertinggi.

Aturan prediksi: pasien diprediksi sakit jika probabilitas ≥ t.

---

## 8. Skenario dan Metrik

| Skenario | Model | Threshold | Fungsi |
|---|---|---|---|
| S1 | Decision Tree | 0,50 | Baseline |
| S2 | Decision Tree | Hasil penyetelan | **Model usulan** |
| S3 | K-NN | 0,50 | Pembanding |
| S4 | K-NN | Hasil penyetelan | Pembanding dengan perlakuan sama |

S1 vs S2 dan S3 vs S4 mengukur efek penyetelan threshold; S2 vs S4 membandingkan kedua model.

**Metrik:** recall (utama), precision, specificity, F1, F2, akurasi, ROC-AUC, PR-AUC, dan confusion matrix.

---

## 9. Analisis Lanjutan

| Analisis | Tujuan |
|---|---|
| Uji McNemar eksak | Signifikansi perbedaan dua skenario pada pasien yang sama |
| Repeated stratified 5×5 CV | Stabilitas hasil, threshold dipilih ulang di setiap fold |
| Kurva kompleksitas (max_depth, k) | Analisis overfitting |
| Profil false negative | Karakteristik pasien sakit yang terlewat |
| Recall per jenis kelamin | Potensi bias |
| Aturan pohon & feature importance | Interpretasi, dibandingkan dengan EDA |
| Indikator data hilang | Sensitivitas terhadap Cholesterol = 0 |
| PCA pada K-NN | Pengaruh reduksi dimensi |

---

## 10. Keputusan Final (hasil program)

| Item | Hasil |
|---|---|
| Decision Tree terbaik | entropy, max_depth = 6, min_samples_leaf = 20 (PR-AUC validasi 0,9062) |
| K-NN terbaik | k = 21, weights = distance (PR-AUC validasi 0,9135) |
| Threshold terpilih | Decision Tree 0,41; K-NN 0,46 |
| Indikator data hilang | Tidak dipakai (efek tidak konsisten antar-model) |
| PCA | Tidak dipakai (tidak meningkatkan kinerja) |
