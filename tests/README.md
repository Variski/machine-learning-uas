# Pengujian & Evaluasi

**Penanggung jawab:** Cantika Berliana Rahmasari (23081010245) — Penguji & Evaluator

Jalankan dari folder utama repositori:

```bash
pytest -q
```

`test_pipeline.py` berisi 19 pengujian:

| Pengujian | Yang diperiksa |
|---|---|
| `test_dataset_sesuai_artikel` | 918 pasien, 508 sakit, 172 Cholesterol = 0, 1 RestingBP = 0 |
| `test_split_stratifikasi` | 734 latih / 184 uji, proporsi kelas sama |
| `test_jumlah_fitur_20` | 20 fitur setelah one-hot |
| `test_tidak_ada_kebocoran_imputasi` | Median imputasi hanya dari data latih |
| `test_knn_scratch_identik_sklearn` (10 konfigurasi) | K-NN buatan sendiri = `KNeighborsClassifier` |
| `test_knn_jarak_nol_distance` | Kasus khusus tetangga berjarak 0 |
| `test_select_threshold_*` | Aturan threshold terbesar dengan recall ≥ target dan cadangan F2 |
| `test_evaluate_dan_mcnemar` | Confusion matrix dan uji McNemar |
| `test_hasil_sama_dengan_versi_awal` | Parameter & threshold sama dengan draf artikel |

Hasil evaluasi (S1–S4, McNemar, repeated CV, analisis kesalahan, bias) dihasilkan oleh `main.py` ke `results/`. Ringkasannya ada di `results/ringkasan_hasil.md`.
