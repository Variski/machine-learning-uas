# Dokumentasi Dataset

**Penanggung jawab:** Defina Aulia Salsabila (23081010280) — Perancang Eksperimen & Pengelola Data

## 1. Identitas

| Item | Keterangan |
|---|---|
| Nama | Heart Failure Prediction Dataset |
| Kurator | fedesoriano |
| Platform | Kaggle |
| Tahun | 2021 (September) |
| URL | https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction |
| File | `heart.csv` (918 baris × 12 kolom) |
| Lokasi di repositori | `program/data/heart.csv` |

**Sitasi (IEEE):**
> fedesoriano, "Heart Failure Prediction Dataset," Kaggle, Sep. 2021. [Online]. Tersedia: https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

## 2. Lisensi

| Item | Isi |
|---|---|
| Lisensi resmi | **Open Database License (ODbL) v1.0** — di Kaggle tertulis: "Database: Open Database, Contents: © Original Authors" |
| Kewajiban atribusi | Ya — sitasi di atas dicantumkan di artikel (referensi [2]) |

## 3. Asal Data

Dataset ini gabungan lima dataset penyakit jantung yang sebelumnya terpisah: Cleveland, Hungarian, Switzerland, Long Beach VA, dan Statlog (Heart). Data berasal dari rumah sakit dan negara yang berbeda dengan prosedur pencatatan yang berbeda. Hal ini kemungkinan menjadi penyebab banyaknya nilai `Cholesterol = 0` dan dibahas sebagai potensi bias.

## 4. Deskripsi Fitur

| No | Kolom | Tipe | Satuan / Nilai | Keterangan |
|---|---|---|---|---|
| 1 | `Age` | Numerik | tahun (28–77) | Usia pasien |
| 2 | `Sex` | Kategorikal | M, F | Jenis kelamin |
| 3 | `ChestPainType` | Kategorikal | TA, ATA, NAP, ASY | Tipe nyeri dada: Typical Angina, Atypical Angina, Non-Anginal Pain, Asymptomatic |
| 4 | `RestingBP` | Numerik | mm Hg (0–200) | Tekanan darah istirahat |
| 5 | `Cholesterol` | Numerik | mg/dl (0–603) | Kolesterol serum |
| 6 | `FastingBS` | Biner | 0, 1 | Gula darah puasa > 120 mg/dl |
| 7 | `RestingECG` | Kategorikal | Normal, ST, LVH | Hasil EKG istirahat |
| 8 | `MaxHR` | Numerik | bpm (60–202) | Detak jantung maksimum |
| 9 | `ExerciseAngina` | Kategorikal | Y, N | Angina akibat olahraga |
| 10 | `Oldpeak` | Numerik | −2,6 sampai 6,2 | Depresi segmen ST |
| 11 | `ST_Slope` | Kategorikal | Up, Flat, Down | Kemiringan segmen ST saat puncak latihan |
| 12 | `HeartDisease` | **Target** | 0, 1 | 1 = penyakit jantung, 0 = normal |

## 5. Statistik Ringkas

| Item | Nilai |
|---|---|
| Jumlah pasien | 918 |
| Duplikat | 0 |
| Nilai kosong (NaN) di file asli | 0 |
| Kelas sakit : normal | 508 (55,3%) : 410 (44,7%) |
| Laki-laki : perempuan | 725 (79,0%) : 193 (21,0%) |

## 6. Masalah Kualitas Data

| Masalah | Jumlah | Penanganan |
|---|---|---|
| `Cholesterol = 0` | 172 (18,7%) | → NaN, imputasi median di dalam Pipeline (fit pada data latih) |
| `RestingBP = 0` | 1 | → NaN, imputasi median di dalam Pipeline |
| Outlier (aturan IQR) | RestingBP 27, Cholesterol 23, Oldpeak 16, MaxHR 2, Age 0 | Tidak dihapus — masih dalam rentang klinis |
| `Oldpeak` negatif | 13 | Dipertahankan sebagai nilai sah |
| Jenis kelamin tidak seimbang | 79% laki-laki | Recall dievaluasi per jenis kelamin |
| Gabungan beberapa sumber | — | Dibahas sebagai keterbatasan generalisasi |

## 7. Etika Data

- Dataset **tidak memuat identitas pribadi** (tanpa nama, nomor rekam medis, tanggal lahir, atau lokasi). Data sudah anonim sejak dipublikasikan.
- Dataset bersifat publik dan dipakai sesuai lisensinya, dengan atribusi kepada kurator.
- Model yang dibangun **bukan alat diagnosis**. Hasilnya hanya untuk penelitian dan pembelajaran, dan diposisikan sebagai alat bantu skrining.
