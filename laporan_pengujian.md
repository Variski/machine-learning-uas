# Laporan Pengujian

**Penguji:** Cantika Berliana Rahmasari (23081010245) — Penguji & Evaluator
**Objek uji:** folder `program/` pada repositori https://github.com/Variski/machine-learning-uas

---

## 1. Tujuan Pengujian

1. Memastikan alur program berjalan dari awal sampai akhir tanpa error.
2. Memastikan tidak ada kebocoran data dan K-NN buatan sendiri bekerja benar.
3. Memastikan hasil dapat diulang (reprodusibel) dan angkanya sama dengan artikel.

## 2. Lingkungan Uji

| Item | Uji 1 (lingkungan cloud) | Uji 2 (laptop penguji) |
|---|---|---|
| Sistem operasi | Linux x86_64 (glibc 2.39) | Windows 11 (build 26300) |
| CPU | 2 core | Intel Core i5-13450HX, 10 core (16 thread) |
| Python | 3.13.18 | 3.12.10 |
| numpy / pandas / scikit-learn / scipy / matplotlib | 2.5.3 / 3.0.5 / 1.9.1 / 1.18.1 / 3.11.2 (sesuai `requirements.txt`) | 2.5.3 / 3.0.5 / 1.9.1 / 1.18.1 / 3.11.2 |

Langkah yang dijalankan (dari folder `program/`):

```bash
pip install -r requirements.txt
pytest -v
python main.py
```

## 3. Hasil Pengujian Otomatis (`pytest -v`)

| No | Pengujian | Yang diperiksa | Hasil |
|---|---|---|---|
| 1 | `test_dataset_sesuai_artikel` | 918 pasien, 508 sakit, 172 Cholesterol = 0, 1 RestingBP = 0 | ✅ Lulus |
| 2 | `test_split_stratifikasi` | 734 latih / 184 uji (102 sakit), proporsi kelas sama | ✅ Lulus |
| 3 | `test_jumlah_fitur_20` | 20 fitur setelah one-hot | ✅ Lulus |
| 4 | `test_tidak_ada_kebocoran_imputasi` | Median imputasi hanya dari data latih | ✅ Lulus |
| 5–14 | `test_knn_scratch_identik_sklearn` (k = 1, 3, 5, 15, 31 × uniform/distance) | Prediksi & probabilitas K-NN buatan sendiri = `KNeighborsClassifier` | ✅ 10/10 Lulus |
| 15 | `test_knn_jarak_nol_distance` | Kasus tetangga berjarak 0 pada bobot distance | ✅ Lulus |
| 16 | `test_select_threshold_memilih_terbesar` | Threshold terbesar dengan recall ≥ target | ✅ Lulus |
| 17 | `test_select_threshold_fallback_f2` | Cadangan F2 bila target tidak tercapai | ✅ Lulus |
| 18 | `test_evaluate_dan_mcnemar` | Confusion matrix dan uji McNemar | ✅ Lulus |
| 19 | `test_hasil_sama_dengan_versi_awal` | Parameter DT dan threshold sama dengan draf artikel | ✅ Lulus |

Output Uji 1:

```
============================== 19 passed in 5.21s ==============================
```

## 4. Hasil Menjalankan `main.py`

| Item | Uji 1 | Uji 2 |
|---|---|---|
| Status | Selesai tanpa error, 9 tahap | Selesai tanpa error, 9 tahap |
| Waktu | 49 detik | 73,9 detik |
| Keluaran | `results/ringkasan_hasil.md`, `results/hasil.json`, 22 tabel CSV, 12 grafik (+6 grafik artikel dari `make_article_figures.py`) | ringkasan_hasil.md, hasil.json, 22 tabel CSV, 18 grafik |

## 5. Verifikasi K-NN Buatan Sendiri

Pada parameter dan fold yang sama, K-NN buatan sendiri dibandingkan dengan `KNeighborsClassifier` (`results/tables/verifikasi_knn_scratch.csv`):

| k | weights | Prediksi identik | Selisih probabilitas maks |
|---|---|---|---|
| 1, 3, 5, 15, 21, 31 | uniform | 734/734 untuk setiap k | 0 |
| 1, 3, 5, 15, 21, 31 | distance | 734/734 untuk setiap k | ≤ 5,6 × 10⁻¹⁶ |

Selisih probabilitas hanya akibat pembulatan bilangan pecahan, sehingga implementasi dinyatakan **benar**.

## 6. Uji Reprodusibilitas (Angka Kunci vs Artikel)

| Item | Artikel | Uji 1 | Uji 2 |
|---|---|---|---|
| Parameter Decision Tree | entropy, depth 6, leaf 20 | ✅ sama | ✅ sama |
| Parameter K-NN | k = 21, distance | ✅ sama | ✅ sama |
| Threshold DT / K-NN | 0,41 / 0,46 | ✅ sama | ✅ sama |
| Recall S1 / S2 | 0,873 / 0,892 | ✅ sama | ✅ sama |
| Recall S3 / S4 | 0,912 / 0,941 | ✅ sama | ✅ sama |
| McNemar S2 vs S4 (p) | 0,006 | ✅ sama | ✅ sama |
| Recall DT disetel (repeated CV) | 0,911 ± 0,030 | ✅ sama | ✅ sama |

Program dijalankan dua kali dari salinan bersih (tanpa folder `results/`) di lingkungan Uji 1, dan seluruh angka di `results/hasil.json` identik (kecuali waktu komputasi eksperimen PCA, yang memang bergantung pada mesin).

## 7. Kesimpulan

Seluruh 19 pengujian lulus, program berjalan tanpa error, K-NN buatan sendiri terbukti identik dengan scikit-learn, dan hasil eksperimen dapat diulang dengan angka yang sama persis dengan artikel. Program memenuhi syarat reprodusibilitas pada panduan final project.
