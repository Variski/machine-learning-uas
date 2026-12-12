# Catatan Interpretasi EDA

**Penulis:** Defina Aulia Salsabila (23081010280) — Perancang Eksperimen & Pengelola Data
**Sumber angka:** `program/results/ringkasan_hasil.md`, `program/results/tables/eda_asosiasi_fitur.csv`, dan grafik `program/results/figures/fig02*.png`

---

## 1. Gambaran Dataset

- **Jumlah data:** 918 pasien, 11 fitur klinis + 1 target.
- **Duplikat:** tidak ada.
- **Nilai kosong:** tidak ada NaN di file asli, tetapi ada nilai 0 yang mustahil secara klinis (bagian 3).

## 2. Distribusi Kelas Target

Sebanyak 508 pasien (55,3%) sakit jantung dan 410 (44,7%) normal (`fig02a_eda_kategorikal.png`). Kelas relatif seimbang, sehingga tidak perlu *oversampling*. Meskipun begitu, akurasi tetap bukan metrik utama: dalam skrining, yang paling penting adalah berapa pasien sakit yang tertangkap, sehingga penelitian ini memakai **recall** sebagai metrik utama.

## 3. Data Hilang (`Cholesterol = 0`, `RestingBP = 0`)

Ada 172 pasien (18,7%) dengan `Cholesterol = 0` dan 1 pasien dengan `RestingBP = 0`. Nilai 0 tidak mungkin secara klinis, jadi diperlakukan sebagai data hilang.

Temuan penting: **88,4%** pasien dengan `Cholesterol = 0` sakit jantung, jauh di atas 47,7% pada pasien lain. Artinya data ini **tidak hilang secara acak**. Kemungkinan besar penyebabnya adalah sumber data tertentu yang tidak mencatat kolesterol (dataset ini gabungan dari 5 sumber).

Imputasi median dilakukan **di dalam Pipeline**, bukan langsung di data, agar median hanya dihitung dari data latih. Jika median dihitung dari seluruh data, informasi dari data uji ikut bocor ke pelatihan.

## 4. Fitur yang Paling Berkaitan dengan Target

Diukur dengan Cramér's V (kategorikal) dan rank-biserial |r| (numerik) (`fig02c_eda_asosiasi.png`).

| Peringkat | Fitur | Nilai | Temuan |
|---|---|---|---|
| 1 | ST_Slope | V = 0,62 | Pasien dengan kemiringan ST *Flat* (82,8% sakit) dan *Down* (77,8%) jauh lebih berisiko daripada *Up* (19,7%) |
| 2 | ChestPainType | V = 0,54 | Nyeri dada asimtomatik (ASY) justru paling berisiko: 79,0% sakit, dibanding ATA hanya 13,9% |
| 3 | ExerciseAngina | V = 0,49 | 85,2% pasien dengan angina saat olahraga sakit, dibanding 35,1% tanpa angina |
| 4 | Oldpeak | \|r\| = 0,47 | Depresi ST lebih besar pada pasien sakit |
| 5 | MaxHR | \|r\| = 0,47 | Detak jantung maksimum lebih rendah pada pasien sakit |

Temuan ini masuk akal secara klinis: perubahan segmen ST dan angina saat olahraga adalah tanda iskemia jantung yang umum dipakai dalam uji latih jantung. Fitur dengan asosiasi terlemah adalah RestingBP (0,13), Cholesterol (0,13), dan RestingECG (0,11).

## 5. Fitur Numerik dan Outlier

Dengan aturan IQR, outlier terbanyak ada pada RestingBP (27), Cholesterol (23), dan Oldpeak (16); MaxHR hanya 2 dan Age tidak ada (`fig02b_eda_numerik.png`). Outlier **tidak dihapus** karena nilainya masih dalam rentang klinis yang mungkin (misalnya kolesterol 603 mg/dl atau tekanan darah 200 mm Hg), dan Decision Tree tahan terhadap outlier. Untuk K-NN, efek skala ditangani dengan StandardScaler. `Oldpeak` negatif (13 pasien) dipertahankan karena merupakan nilai yang sah.

## 6. Komposisi Jenis Kelamin (Potensi Bias)

Pasien laki-laki 79,0% dan perempuan 21,0%. Proporsi sakit pada laki-laki 63,2%, sedangkan pada perempuan hanya 25,9%. Risikonya, model lebih banyak belajar dari pola laki-laki sehingga kinerjanya pada perempuan bisa lebih rendah. Hal ini dicek pada tahap evaluasi dengan menghitung recall per jenis kelamin. Hasilnya, recall perempuan memang lebih rendah 8–14 poin (lihat `evaluasi/catatan_evaluasi.md`).

## 7. Hasil Pembagian Data

| Bagian | Jumlah | % Sakit | % Perempuan | % Cholesterol hilang |
|---|---|---|---|---|
| Seluruh data | 918 | 55,3 | 21,0 | 18,7 |
| Latih | 734 | 55,3 | 21,1 | 17,6 |
| Uji | 184 | 55,4 | 20,7 | 23,4 |
| Fold 1 | 147 | 55,1 | 21,1 | 19,7 |
| Fold 2 | 147 | 55,1 | 17,7 | 17,0 |
| Fold 3 | 147 | 55,1 | 23,1 | 19,7 |
| Fold 4 | 147 | 55,8 | 25,2 | 11,6 |
| Fold 5 | 146 | 55,5 | 18,5 | 19,9 |

Proporsi kelas sakit hampir sama di semua bagian (55,1–55,8%), menandakan stratifikasi berhasil. Proporsi perempuan dan data kolesterol hilang sedikit bervariasi karena tidak ikut distratifikasi; data uji berisi sedikit lebih banyak data kolesterol hilang (23,4%).

## 8. Kesimpulan dan Rekomendasi untuk Pemodelan

1. Nilai 0 pada Cholesterol dan RestingBP harus diubah menjadi data hilang dan diimputasi di dalam Pipeline.
2. Recall dijadikan metrik utama; PR-AUC dipakai untuk memilih hyperparameter karena tidak bergantung threshold.
3. K-NN wajib memakai StandardScaler karena skala fitur sangat berbeda (Oldpeak ±1 vs Cholesterol ±200).
4. Fitur ST_Slope dan ChestPainType diperkirakan menjadi pemisah utama pohon keputusan. Hal ini terbukti: keduanya menjadi fitur terpenting Decision Tree (0,58 dan 0,18).
5. Kinerja per jenis kelamin dan pengaruh data kolesterol hilang perlu dianalisis di tahap evaluasi.

---

## Persiapan Presentasi (Pertanyaan yang Mungkin Diajukan Dosen)

| Pertanyaan | Jawaban singkat |
|---|---|
| Mengapa nilai 0 pada Cholesterol dianggap data hilang? | Kolesterol serum tidak mungkin 0 mg/dl pada manusia hidup. Nilai 0 adalah kode untuk data yang tidak dicatat. |
| Mengapa imputasi tidak dilakukan sebelum split? | Agar median hanya dihitung dari data latih. Kalau dihitung dari seluruh data, informasi data uji bocor ke pelatihan (data leakage). |
| Mengapa memakai stratified split dan CV? | Agar proporsi pasien sakit sama di data latih, uji, dan setiap fold, sehingga evaluasi adil dan stabil. |
| Mengapa outlier tidak dihapus? | Nilainya masih mungkin secara klinis. Menghapusnya berarti membuang pasien nyata, dan Decision Tree tahan terhadap outlier. |
| Apa potensi bias dataset ini? | 79% pasien laki-laki dan data berasal dari 5 sumber luar Indonesia. Data kolesterol hilang juga tidak acak (88,4% sakit). |
