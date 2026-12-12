# Kajian Pustaka

**Penulis:** Maulidya Khairina Balqis (23081010276) — Penulis Artikel Ilmiah
**Dipakai untuk:** Pendahuluan (celah penelitian), Tinjauan Pustaka, dan justifikasi metode di artikel

Nomor dalam kurung siku mengikuti nomor referensi di artikel final.

---

## 1. Penelitian Terkait (Prediksi Penyakit Jantung)

| No | Penulis (Tahun) | Sumber | Dataset | Metode | Hasil utama | Threshold disetel? | Celah / relevansi |
|---|---|---|---|---|---|---|---|
| [3] | Chulde-Fernández dkk. (2025) | *Life* (MDPI), vol. 15, no. 3 | Heart Failure Prediction (918 pasien) | Random Forest, Decision Tree, K-NN, dll. | Akurasi RF 92%, DT 90%, K-NN 74% | Tidak (0,5) | Fokus akurasi; menghapus outlier dan *oversampling*; K-NN dilaporkan lemah |
| [4] | Nugraha & Syarif (2024) | *Techno.Com*, vol. 23, no. 4 | Heart Failure Prediction | Beberapa algoritma klasifikasi | RF terbaik (95%), K-NN terendah (76%) | Tidak (0,5) | Fokus akurasi; recall dan false negative tidak dibahas mendalam |
| [5] | Pradana dkk. (2024) | *JIFoSI*, vol. 5, no. 3 | Data penyakit jantung | C4.5 + seleksi fitur, CV 10-fold | Recall 0,918 pada skenario terbaik | Tidak (0,5) | Sudah melaporkan recall, tetapi tanpa penyetelan threshold dan tanpa pembanding pada protokol yang sama |
| [6] | Antika dkk. (2023) | *JATI*, vol. 7, no. 6 | Dataset penyakit jantung lain | Decision Tree | Akurasi 93,44%, recall hanya 75% | Tidak (0,5) | Bukti bahwa akurasi tinggi tidak menjamin pasien sakit tertangkap |

## 2. Rujukan Metode dan Teori

| No | Rujukan | Dipakai untuk |
|---|---|---|
| [7] | Collell dkk. (2018), *Neurocomputing* — threshold-moving | Justifikasi inovasi: threshold dapat disetel setelah pelatihan sesuai metrik yang dituju |
| [8] | Breiman dkk. (1984), *Classification and Regression Trees* | Dasar teori Decision Tree (CART), Gini, entropy |
| [9] | Cover & Hart (1967), *IEEE Trans. Information Theory* | Dasar teori K-Nearest Neighbors |
| [10] | Saito & Rehmsmeier (2015), *PLoS ONE* | Alasan memakai PR-AUC (fokus kelas positif) |
| [11] | Kohavi (1995), *IJCAI* | Dasar stratified k-fold cross-validation |
| [12] | Pedregosa dkk. (2011), *JMLR* — scikit-learn | Pustaka yang dipakai; pipeline anti-kebocoran |
| [13] | Dietterich (1998), *Neural Computation* | Uji McNemar untuk membandingkan dua pengklasifikasi |

Rujukan pendukung: WHO (2025) untuk data epidemiologi [1] dan fedesoriano (2021) untuk dataset [2].

## 3. Pengelompokan untuk Tinjauan Pustaka

| Kelompok | Rujukan | Dipakai untuk menjelaskan |
|---|---|---|
| Prediksi penyakit jantung dengan Decision Tree | [3], [5], [6] | Justifikasi metode utama |
| K-NN dan metode lain pada dataset yang sama | [3], [4] | Justifikasi metode pembanding |
| Penyetelan threshold / evaluasi berorientasi recall | [7], [10] | Justifikasi inovasi |
| Validasi dan uji statistik | [11], [13] | Skema pengujian |

## 4. Rumusan Celah Penelitian

Penelitian [3]–[6] menerapkan Decision Tree, K-NN, dan algoritma lain untuk prediksi penyakit jantung, dan sebagian besar melaporkan akurasi pada threshold keputusan bawaan 0,5. Hanya [5] yang menonjolkan recall, sedangkan [6] menunjukkan bahwa akurasi 93,44% dapat disertai recall hanya 75%. Padahal, dalam skrining, pasien sakit yang dinyatakan sehat (false negative) adalah kesalahan paling berbahaya, dan threshold dapat disetel setelah pelatihan sesuai metrik yang dituju [7]. Selain itu, K-NN sering dilaporkan lemah [3], [4] tanpa analisis pengaruh normalisasi dan pemilihan k. Oleh karena itu, penelitian ini menyetel threshold Decision Tree dari probabilitas *out-of-fold* untuk mencapai recall ≥ 0,90, lalu membandingkannya secara adil dengan K-NN pada protokol pengujian yang sama, disertai analisis kesalahan dan bias.
