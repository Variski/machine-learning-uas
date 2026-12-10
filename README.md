# Prediksi Risiko Penyakit Jantung Menggunakan Decision Tree dengan Penyetelan Threshold Berorientasi Recall

Final Project Machine Learning · Kelompok 4

## Anggota Kelompok

| No | Nama | NPM |
|---|---|---|
| 1 | Deva Helal Eka Variski | 23081010313 |
| 2 | Cantika Berliana Rahmasari | 23081010245 |
| 3 | Maulidya Khairina Balqis | 23081010276 |
| 4 | Defina Aulia Salsabila | 23081010280 |

## Deskripsi

Repositori ini berisi kode Python lengkap untuk artikel ilmiah, mulai dari eksplorasi data sampai analisis kesalahan dan bias. Proyek ini:

- memakai **Decision Tree** (metode utama) dan **K-NN yang ditulis sendiri tanpa pustaka ML** (pembanding);
- menyetel **threshold keputusan** dari probabilitas *out-of-fold* data latih agar **recall ≥ 0,90**, karena dalam skrining pasien sakit yang dinyatakan sehat (*false negative*) paling berbahaya;
- membandingkan kedua model pada **split, fold, dan pra-pemrosesan yang sama**.

## Pembagian Tugas

| Nama | NPM | Peran | Folder / file utama |
|---|---|---|---|
| Defina Aulia Salsabila | 23081010280 | Perancang Eksperimen & Pengelola Data | `docs/`, `program/data/` |
| Deva Helal Eka Variski | 23081010313 | Programmer Model & Pipeline Python | `program/` (`src/`, `main.py`, `notebooks/`) |
| Cantika Berliana Rahmasari | 23081010245 | Penguji & Evaluator | `evaluasi/`, `program/tests/` |
| Maulidya Khairina Balqis | 23081010276 | Penulis Artikel Ilmiah | `artikel/` |

Laporan refleksi individu setiap anggota disimpan di `laporan_refleksi/`.

## Struktur Repositori

```
machine-learning-uas/
├── program/                           # seluruh program Python + hasilnya
│   ├── src/                           # [Deva] kode program
│   │   ├── config.py                  #   seed, rasio split, target recall, grid hyperparameter
│   │   ├── data.py                    #   memuat, membersihkan (0 → NaN), split 80:20
│   │   ├── eda.py                     #   ringkasan data, Cramér's V, rank-biserial
│   │   ├── preprocessing.py           #   pipeline imputasi, one-hot, scaling + model
│   │   ├── knn_scratch.py             #   K-NN tanpa pustaka (hanya NumPy)
│   │   ├── modeling.py                #   grid search, prediksi out-of-fold, pemilihan threshold
│   │   ├── evaluation.py              #   metrik, uji McNemar
│   │   ├── analysis.py                #   repeated CV, overfitting, FN, bias, aturan pohon, PCA
│   │   └── plots.py                   #   grafik hasil
│   ├── main.py                        # [Deva] menjalankan seluruh eksperimen → results/
│   ├── make_article_figures.py        # [Deva] grafik ukuran satu kolom untuk artikel
│   ├── notebooks/                     # [Deva] notebook Colab langkah demi langkah
│   │   └── prediksi_penyakit_jantung.ipynb
│   ├── build_notebook.py              # [Deva] membuat ulang notebook
│   ├── data/                          # [Defina] dataset + instruksi unduh
│   │   └── heart.csv
│   ├── tests/                         # [Cantika] 19 pengujian otomatis
│   │   └── test_pipeline.py
│   ├── results/                       # [Cantika] hasil program: tabel, grafik, ringkasan
│   │   ├── ringkasan_hasil.md
│   │   ├── tables/
│   │   └── figures/
│   └── requirements.txt
├── docs/                              # [Defina] perencanaan eksperimen
├── evaluasi/                          # [Cantika] laporan pengujian & catatan evaluasi
├── artikel/                           # [Balqis] naskah artikel SANTIKA (.docx/.pdf)
└── laporan_refleksi/                  # [Semua] laporan refleksi individu
```

Setiap folder punya `README.md` yang menjelaskan isi dan file yang perlu dilengkapi.

## Cara menjalankan

### Lokal (Python ≥ 3.11)

```bash
git clone https://github.com/Variski/machine-learning-uas.git && cd machine-learning-uas/program
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py          # seluruh eksperimen, ± 1 menit
pytest -q               # pengujian otomatis
```

Semua perintah dijalankan dari folder `program/`. Hasil tersimpan di `program/results/`. Mulailah membaca dari **`program/results/ringkasan_hasil.md`**.

### Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Variski/machine-learning-uas/blob/main/program/notebooks/prediksi_penyakit_jantung.ipynb)

1. Klik tombol di atas untuk membuka notebook di Colab.
2. Pilih *Runtime → Run all*. Sel pertama otomatis meng-*clone* repositori ini dan memasang dependensi.

## Dataset

- **Sumber:** fedesoriano (2021), *Heart Failure Prediction Dataset*, Kaggle: https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction
- Gabungan 5 dataset UCI (Cleveland, Hungarian, Switzerland, Long Beach VA, Statlog), dengan 918 pasien, 11 fitur klinis, dan target `HeartDisease`.
- **Lisensi:** lihat halaman Kaggle di atas. Salinan `program/data/heart.csv` disertakan agar program bisa langsung dijalankan.
- Data sudah anonim (tidak ada identitas pasien).

## Alur eksperimen (sesuai Bab 3 artikel)

1. **EDA**: distribusi kelas, nilai mustahil (Cholesterol = 0 pada 172 pasien, RestingBP = 0 pada 1 pasien), asosiasi fitur.
2. **Pembersihan**: nilai 0 diubah menjadi `NaN`.
3. **Split 80:20 stratifikasi** (`random_state = 42`), menghasilkan 734 data latih dan 184 data uji.
4. **Pipeline**: imputasi median/modus, one-hot (20 fitur), StandardScaler khusus untuk K-NN. Pipeline di-*fit* ulang di setiap fold sehingga tidak ada kebocoran data.
5. **Tuning** dengan grid search 5-fold stratified CV, metrik PR-AUC. DT diuji pada 36 kombinasi, K-NN pada 30 kombinasi.
6. **Threshold** dipilih dari probabilitas *out-of-fold* data latih: *t* terbesar dengan recall ≥ 0,90, atau F2 maksimum bila target tidak tercapai.
7. **Latih ulang** pada seluruh data latih, lalu **uji sekali** pada data uji untuk skenario S1–S4.
8. **Analisis lanjutan**: McNemar, kurva kompleksitas, profil false negative, recall per jenis kelamin, aturan pohon dan feature importance, repeated 5×5 CV, indikator data hilang, PCA.

## Hasil utama (data uji, 184 pasien)

| Skenario | Threshold | Recall | Precision | Specificity | F2 | Akurasi | FN |
|---|---|---|---|---|---|---|---|
| S1 · Decision Tree | 0,50 | 0,873 | 0,824 | 0,768 | 0,862 | 0,826 | 13 |
| S2 · Decision Tree (usulan) | 0,41 | 0,892 | 0,812 | 0,744 | 0,875 | 0,826 | 11 |
| S3 · K-NN | 0,50 | 0,912 | 0,912 | 0,890 | 0,912 | 0,902 | 9 |
| S4 · K-NN | 0,46 | 0,941 | 0,897 | 0,866 | 0,932 | 0,908 | 6 |

Ringkasan temuan:

- Penyetelan threshold menurunkan FN, tetapi pada satu split data uji efeknya kecil dan tidak signifikan (McNemar S1 vs S2: *p* = 1,00).
- Pada **repeated 5×5 CV** (25 fold), threshold yang disetel menaikkan recall Decision Tree dari **0,877 ± 0,029 menjadi 0,911 ± 0,030**, sehingga target 0,90 tercapai secara rata-rata.
- K-NN lebih baik daripada DT pada data uji, dan perbedaannya **signifikan** (McNemar S2 vs S4: *p* = 0,006). Keunggulan DT terletak pada aturan keputusan yang dapat dibaca.
- Model paling sering melewatkan pasien sakit dengan gejala atipikal (ST_Slope *Up*, tanpa nyeri dada ASY, tanpa angina saat olahraga). Recall pada pasien perempuan lebih rendah daripada laki-laki.

Angka lengkap ada di `program/results/ringkasan_hasil.md` dan `program/results/tables/`. Grafik ukuran satu kolom untuk artikel dibuat dengan `python make_article_figures.py` (setelah `main.py`).

## Reprodusibilitas

- Seed tetap `42` untuk split, fold, dan Decision Tree. K-NN deterministik.
- Setelah split, data latih diurutkan menurut nomor baris asli CSV sebelum fold dibentuk. Dengan begitu, hasilnya identik dengan versi awal proyek (`heart-risk-dt-threshold`) yang dipakai pada presentasi progres.
- Versi pustaka dikunci di `program/requirements.txt`. Versi scikit-learn yang berbeda dapat sedikit menggeser parameter terbaik, karena selisih PR-AUC antar-kombinasi teratas (±0,005) jauh lebih kecil dari std antar-fold (±0,03).
- `pytest -q` memeriksa ukuran data dan split, tidak adanya kebocoran imputasi, kesamaan K-NN buatan sendiri dengan `KNeighborsClassifier` (10 konfigurasi), serta logika pemilihan threshold dan McNemar.

## Penggunaan alat bantu AI

Sesuai panduan final project, penggunaan alat bantu AI dalam penyusunan kode dan dokumentasi dicantumkan pada artikel.
