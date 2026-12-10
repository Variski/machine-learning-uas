# Evaluasi & Pengujian

**Penanggung jawab:** Cantika Berliana Rahmasari (23081010245) — Penguji & Evaluator

Folder ini berisi laporan pengujian dan analisis evaluasi. Kode test ada di `program/tests/` dan hasil mentah program ada di `program/results/`.

## Yang perlu dikerjakan

1. **Uji ulang reprodusibilitas di laptop sendiri**
   ```bash
   cd program
   pip install -r requirements.txt
   pytest -q
   python main.py
   ```
   Pastikan 19 test lolos dan angka di `program/results/ringkasan_hasil.md` sama dengan artikel (threshold 0,41 / 0,46; recall S2 = 0,892, S4 = 0,941).

2. **Isi file berikut di folder ini:**

| File | Isi | Status |
|---|---|---|
| `laporan_pengujian.md` | Spesifikasi laptop & versi Python, output `pytest -q`, waktu jalan `main.py`, dan konfirmasi bahwa angka hasil sama | ☐ |
| `catatan_evaluasi.md` | Interpretasi hasil: S1–S4 (Tabel V artikel), uji McNemar, repeated 5×5 CV, kurva overfitting, profil false negative, recall per jenis kelamin | ☐ |

## Sumber angka

| Analisis | File di `program/results/` |
|---|---|
| Hasil data uji S1–S4 | `tables/hasil_data_uji_S1_S4.csv`, `figures/fig04_confusion_matrix.png` |
| Uji McNemar | `tables/uji_mcnemar.csv` |
| Repeated 5×5 CV | `tables/repeated_cv_ringkasan.csv` |
| Overfitting | `tables/overfitting_latih_validasi_uji.csv`, `figures/fig06_kurva_kompleksitas.png` |
| Analisis kesalahan | `tables/profil_fn_vs_tp_S2.csv`, `tables/daftar_pasien_fn_S2.csv` |
| Bias jenis kelamin | `tables/bias_jenis_kelamin_repeated_cv.csv`, `figures/fig09_recall_per_jenis_kelamin.png` |
| Verifikasi K-NN | `tables/verifikasi_knn_scratch.csv` |
