# Perencanaan Eksperimen & Pengelolaan Data

**Penanggung jawab:** Defina Aulia Salsabila (23081010280) — Perancang Eksperimen & Pengelola Data

Folder ini berisi dokumen perencanaan yang menjadi dasar program di `program/src/`.

| File | Isi | Status |
|---|---|---|
| `rancangan_eksperimen.md` | Rumusan masalah, metode utama & pembanding, skema split 80:20 + 5-fold CV, metrik (recall utama), ruang hyperparameter, aturan penyetelan threshold, skenario S1–S4 | ☐ |
| `dataset.md` | Sumber, sitasi, **lisensi** (cek halaman Kaggle), deskripsi 11 fitur, masalah kualitas data (Cholesterol = 0, RestingBP = 0), etika data | ☐ |
| `catatan_eda.md` | Temuan eksplorasi data: distribusi kelas, nilai mustahil, komposisi jenis kelamin, asosiasi fitur (lihat `program/results/figures/fig02*` dan `program/results/tables/eda_asosiasi_fitur.csv`) | ☐ |

Angka di dokumen-dokumen ini harus sama dengan `program/src/config.py` dan `program/results/ringkasan_hasil.md`.
