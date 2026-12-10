# Catatan Evaluasi dan Analisis Kinerja

**Penulis:** Cantika Berliana Rahmasari (23081010245) — Penguji & Evaluator
**Sumber angka:** `program/results/ringkasan_hasil.md` dan `program/results/tables/`

---

## 1. Hasil Skenario S1–S4 pada Data Uji (184 pasien: 102 sakit, 82 normal)

| Skenario | Threshold | Recall | Precision | Specificity | F2 | Akurasi | FN | FP |
|---|---|---|---|---|---|---|---|---|
| S1 · Decision Tree | 0,50 | 0,873 | 0,824 | 0,768 | 0,862 | 0,826 | 13 | 19 |
| **S2 · Decision Tree (usulan)** | **0,41** | **0,892** | **0,812** | **0,744** | **0,875** | **0,826** | **11** | **21** |
| S3 · K-NN | 0,50 | 0,912 | 0,912 | 0,890 | 0,912 | 0,902 | 9 | 9 |
| S4 · K-NN | 0,46 | 0,941 | 0,897 | 0,866 | 0,932 | 0,908 | 6 | 11 |

ROC-AUC / PR-AUC: Decision Tree 0,904 / 0,905; K-NN 0,937 / 0,933.

**Interpretasi:**
- Penyetelan threshold menurunkan false negative pada kedua model: DT 13 → 11, K-NN 9 → 6. Biayanya, false positive naik 2 pasien (precision turun 1,2–1,5 poin). Dalam skrining, pertukaran ini sesuai tujuan.
- Recall DT di data uji (0,892) sedikit di bawah target 0,90, padahal recall *out-of-fold* di data latih 0,906. Dengan hanya 102 pasien sakit, satu pasien ≈ 1% recall, jadi selisih ini masih dalam variasi sampel. Threshold sudah dikunci sebelum data uji dibuka, sehingga hasil dilaporkan apa adanya.
- K-NN unggul di semua metrik.

## 2. Uji Signifikansi McNemar

| Perbandingan | b (A benar, B salah) | c (A salah, B benar) | p (eksak) | Kesimpulan |
|---|---|---|---|---|
| S1 vs S2 | 2 | 2 | 1,000 | Tidak signifikan |
| S3 vs S4 | 2 | 3 | 1,000 | Tidak signifikan |
| S2 vs S4 | 6 | 21 | **0,006** | **Signifikan** (p < 0,05) |

- Efek threshold belum signifikan pada satu data uji karena hanya 4–5 pasien yang prediksinya berubah.
- Perbedaan DT vs K-NN signifikan: dari 27 pasien yang diprediksi berbeda, 21 benar oleh K-NN.

## 3. Stabilitas: Repeated Stratified 5×5 CV (25 fold)

| Model | Threshold | Recall | Precision | Specificity | FN per fold |
|---|---|---|---|---|---|
| DT | 0,50 | 0,877 ± 0,029 | 0,833 ± 0,029 | 0,780 ± 0,048 | 12,5 |
| DT | disetel (0,41 ± 0,06) | **0,911 ± 0,030** | 0,807 ± 0,030 | 0,727 ± 0,055 | 9,0 |
| K-NN | 0,50 | 0,891 ± 0,033 | 0,858 ± 0,026 | 0,817 ± 0,040 | 11,1 |
| K-NN | disetel (0,47 ± 0,02) | 0,903 ± 0,036 | 0,851 ± 0,027 | 0,803 ± 0,043 | 9,9 |

- Penyetelan threshold **konsisten** menaikkan recall DT sebesar 3,4 poin, dan target 0,90 tercapai secara rata-rata. Target tercapai pada 68% fold untuk DT dan 60% untuk K-NN.
- Jadi recall 0,892 di data uji tunggal bukan kegagalan metode, melainkan variasi akibat data uji yang kecil.
- PR-AUC rata-rata K-NN (0,912) tetap lebih tinggi daripada DT (0,892).

## 4. Overfitting

| Model | PR-AUC latih | PR-AUC validasi (CV) | PR-AUC uji |
|---|---|---|---|
| Decision Tree | 0,943 | 0,906 | 0,905 |
| K-NN | 1,000 | 0,913 | 0,933 |

- **Decision Tree:** overfitting ringan (selisih latih–validasi 0,037). Skor validasi dan uji hampir sama, artinya model tergeneralisasi baik. Kurva `max_depth` menunjukkan validasi naik sampai depth 6 lalu sedikit turun, sementara skor latih terus naik; `min_samples_leaf = 20` menahan celah agar tidak membesar.
- **K-NN:** PR-AUC latih 1,000 bukan tanda overfitting parah. Pada bobot *distance*, setiap data latih menjadi tetangga dirinya sendiri (jarak 0). Kinerja K-NN dinilai dari skor validasi. Pada k = 1, model jelas overfitting (validasi 0,779); skor stabil pada k ≥ 15.

## 5. Analisis Kesalahan (False Negative)

S2 melewatkan 11 pasien sakit dan S4 melewatkan 6; 3 pasien terlewat oleh kedua model.

| Karakteristik | FN S2 (n = 11) | TP S2 (n = 91) |
|---|---|---|
| ST_Slope = Up | 81,8% | 14,3% |
| ChestPainType = ASY | 36,4% | 78,0% |
| ExerciseAngina = Y | 27,3% | 64,8% |
| Rata-rata MaxHR | 149,0 | 128,3 |
| Rata-rata Oldpeak | 0,86 | 1,55 |
| Rata-rata Age | 55,7 | 55,8 |
| Cholesterol hilang | 36,4% | 35,2% |

- Pasien yang terlewat **bergejala atipikal**: ST naik, bukan nyeri dada asimtomatik, tanpa angina saat olahraga, detak jantung maksimum tinggi, dan depresi ST rendah. Profilnya mirip pasien sehat.
- Usia dan data kolesterol hilang tidak membedakan kedua kelompok.
- 7 dari 11 pasien FN memperoleh probabilitas ≤ 0,105 (jatuh ke daun yang didominasi pasien normal), sehingga **tidak bisa ditangkap hanya dengan menurunkan threshold**. Hanya 4 pasien yang berada dekat threshold (0,25–0,30).
- Dampaknya: pasien bergejala atipikal tetap memerlukan penilaian klinis. Model tidak boleh menjadi satu-satunya dasar keputusan.

## 6. Potensi Bias: Jenis Kelamin

Data uji hanya berisi 6 pasien perempuan yang sakit, sehingga recall per kelompok dihitung dari gabungan 25 fold repeated CV.

| Model | Threshold | Recall laki-laki | Recall perempuan | Precision laki-laki | Precision perempuan |
|---|---|---|---|---|---|
| DT | 0,50 | 0,885 | 0,804 | 0,874 | 0,560 |
| DT | disetel | 0,919 | 0,840 | 0,852 | 0,521 |
| K-NN | 0,50 | 0,904 | 0,768 | 0,879 | 0,676 |
| K-NN | disetel | 0,915 | 0,792 | 0,874 | 0,664 |

- Recall perempuan lebih rendah 8–14 poin di semua skenario, dan precision-nya juga jauh lebih rendah.
- Penyebabnya: data didominasi laki-laki (79%) dan prevalensi sakit pada perempuan lebih rendah (25,9% vs 63,2%).
- Penyetelan threshold menaikkan recall kedua kelompok, tetapi **tidak menutup kesenjangan**. Ini dicatat sebagai keterbatasan dan saran pengembangan.

## 7. Eksperimen Tambahan

| Eksperimen | Hasil | Keputusan |
|---|---|---|
| Indikator Cholesterol hilang | K-NN membaik (PR-AUC 0,9135 → 0,9172; recall uji 0,951), DT memburuk (0,9062 → 0,8985; recall uji 0,833) | Tidak dipakai, karena efek tidak konsisten |
| PCA pada K-NN | 2 / 5 / 8 komponen: PR-AUC 0,840 / 0,890 / 0,912; tanpa PCA 0,914; 15 komponen identik dengan tanpa PCA | Tidak dipakai; one-hot membuat 20 kolom hanya berdimensi 15 |

## 8. Kesimpulan Evaluasi

1. Penyetelan threshold berorientasi recall terbukti menurunkan false negative dan, pada repeated CV, membawa recall DT melampaui target 0,90.
2. K-NN lebih akurat secara signifikan; Decision Tree unggul pada interpretabilitas.
3. Kesalahan terbesar ada pada pasien bergejala atipikal dan pasien perempuan.
4. Sistem layak sebagai **alat bantu skrining**, bukan alat diagnosis.
