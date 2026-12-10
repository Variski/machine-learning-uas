"""Membuat notebooks/prediksi_penyakit_jantung.ipynb (penjelasan langkah demi langkah)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Prediksi Risiko Penyakit Jantung Menggunakan Decision Tree dengan Penyetelan Threshold Berorientasi Recall

**Final Project Machine Learning · Kelompok 4**

Notebook ini menjalankan seluruh alur penelitian langkah demi langkah dan menjelaskan **apa** yang dilakukan setiap langkah serta **mengapa**. Logika program ada di folder `src/`; notebook ini memanggil fungsi-fungsi tersebut dan menampilkan hasil antaranya.

| Langkah | Isi | Bagian artikel |
|---|---|---|
| 0 | Persiapan lingkungan | – |
| 1 | Eksplorasi data (EDA) | 3.1 |
| 2 | Pembersihan & split 80:20 | 3.1–3.2 |
| 3 | Pipeline pra-pemrosesan | 3.2 |
| 4 | K-NN tanpa pustaka + verifikasi | 3.4, 4.2 |
| 5 | Tuning hyperparameter (5-fold CV, PR-AUC) | 3.4, 4.1 |
| 6 | Probabilitas out-of-fold & penyetelan threshold | 3.5, 4.3–4.4 |
| 7 | Evaluasi data uji S1–S4 | 4.5 |
| 8 | Uji McNemar | 4.7 |
| 9 | Overfitting | 4.7 |
| 10 | Analisis kesalahan (false negative) | 4.7 |
| 11 | Bias jenis kelamin | 4.7 |
| 12 | Interpretasi Decision Tree | 4.7 |
| 13 | Stabilitas: repeated 5×5 CV | 4.7 |
| 14 | Eksperimen tambahan: indikator data hilang & PCA | 4.7 |
""")

md("""
## 0. Persiapan lingkungan

**Google Colab:** jalankan sel berikut. Repositori akan di-*clone* otomatis dari `REPO_URL`.

**Lokal (Jupyter):** jalankan notebook dari folder `program/notebooks/`; sel ini otomatis pindah ke folder `program/`.
""")
code("""
import os, sys
REPO_URL = "https://github.com/Variski/machine-learning-uas.git"

if "google.colab" in sys.modules:
    if not os.path.exists("machine-learning-uas"):
        if os.path.exists("/content/machine-learning-uas.zip"):
            !unzip -q /content/machine-learning-uas.zip -d /content
        else:
            !git clone -q {REPO_URL}
    os.chdir("/content/machine-learning-uas/program")
    !pip install -q -r requirements.txt
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")

sys.path.insert(0, os.getcwd())
print("Folder kerja:", os.getcwd())
""")
code("""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
from src import config as C, data, eda, preprocessing as P, modeling as M, evaluation as E, analysis as A, plots
from src.knn_scratch import KNNScratch
pd.set_option("display.precision", 3)
print("Seed:", C.SEED, "| target recall:", C.TARGET_RECALL)
""")

md("""
## 1. Eksplorasi data

Dataset: **Heart Failure Prediction Dataset** (fedesoriano, Kaggle 2021), gabungan 5 dataset UCI (Cleveland, Hungarian, Switzerland, Long Beach VA, Statlog). Target `HeartDisease`: 1 = penyakit jantung, 0 = normal.

Hal yang dicari pada tahap ini:
1. Apakah kelas seimbang? (menentukan perlu tidaknya penanganan ketidakseimbangan)
2. Apakah ada nilai yang tidak masuk akal? (misalnya kolesterol 0)
3. Fitur mana yang paling berhubungan dengan target?
""")
code("""
raw = data.load_raw()
display(raw.head())
display(raw.describe().T)
pd.Series(eda.summary(raw))
""")
md("""
**Temuan penting.** Ada **172 pasien dengan Cholesterol = 0** dan 1 pasien dengan RestingBP = 0. Nilai 0 mustahil secara klinis, jadi ini sebenarnya data hilang. Proporsi pasien sakit di kelompok ini **88,4%**, jauh di atas 47,7% pada pasien lain. Artinya data ini kemungkinan **tidak hilang secara acak** (lihat eksperimen tambahan di langkah 14).

Kekuatan hubungan fitur dengan target diukur dengan **Cramér's V** untuk fitur kategorikal dan **rank-biserial |r|** untuk fitur numerik:
""")
code("""
assoc = eda.association_table(data.clean(raw))
display(assoc)
plots.eda_figures(raw, assoc)
for f in ["fig02a_eda_kategorikal.png", "fig02b_eda_numerik.png", "fig02c_eda_asosiasi.png"]:
    display(Image(C.FIG_DIR / f, width=850))
""")

md("""
## 2. Pembersihan dan pembagian data

* Nilai 0 pada `Cholesterol` dan `RestingBP` diubah menjadi `NaN`. **Imputasinya tidak dilakukan di sini**, karena median harus dihitung dari data latih saja.
* Data dibagi **80:20 dengan stratifikasi** (proporsi sakit/normal sama di kedua bagian) dan `random_state = 42`.
* Setelah split, data latih **diurutkan menurut nomor baris asli CSV**. Urutan ini menentukan isi setiap fold, sehingga hasilnya identik dengan versi awal proyek yang dipresentasikan pada progres pertemuan ke-13.
* Data uji **disimpan dan baru dibuka sekali** di langkah 7. Semua keputusan (hyperparameter, threshold) diambil dari data latih.
""")
code("""
df = data.clean(raw)
Xtr, Xte, ytr, yte = data.train_test(df)
print(f"Latih: {len(Xtr)} ({ytr.mean():.1%} sakit) | Uji: {len(Xte)} ({yte.sum()} sakit, {(yte==0).sum()} normal)")
print("Data hilang di data latih:\\n", Xtr.isna().sum()[Xtr.isna().sum() > 0])
""")

md("""
## 3. Pipeline pra-pemrosesan

| Jenis fitur | Decision Tree | K-NN |
|---|---|---|
| Numerik (5) | imputasi median | imputasi median → StandardScaler |
| Biner (1) | imputasi modus | imputasi modus |
| Kategorikal (5) | one-hot encoding | one-hot encoding |

**Mengapa K-NN perlu standardisasi tetapi DT tidak?** K-NN menghitung jarak. Tanpa standardisasi, fitur berskala besar seperti Cholesterol (±200) akan mendominasi fitur berskala kecil seperti Oldpeak (±1). Decision Tree hanya membandingkan satu fitur dengan ambang (misalnya `MaxHR <= 136,5`), sehingga skala tidak berpengaruh.

**Mengapa memakai `Pipeline`?** Di dalam cross-validation, pipeline di-*fit* ulang di setiap fold latih. Median, mean, dan std dari fold validasi tidak pernah ikut dihitung, sehingga tidak terjadi **kebocoran data** (*data leakage*).
""")
code("""
prep_knn = P.make_preprocessor(scale=True).fit(Xtr)
names = prep_knn.get_feature_names_out()
print(len(names), "fitur setelah one-hot:\\n", list(names))
pd.DataFrame(prep_knn.transform(Xtr[:5]), columns=names).round(2)
""")

md("""
## 4. K-NN yang ditulis sendiri (tanpa pustaka ML)

Panduan proyek menyarankan minimal satu algoritma diimplementasikan tanpa pustaka siap pakai. File `src/knn_scratch.py` hanya memakai NumPy:

1. **fit**: menyimpan data latih (K-NN adalah *lazy learner*).
2. **kneighbors**: jarak Euclidean $d(a,b)=\\sqrt{\\sum_j (a_j-b_j)^2}$ ke semua data latih, lalu ambil *k* terkecil.
3. **predict_proba**: proporsi suara tetangga per kelas. Pada `weights="distance"` setiap suara dibobot $1/d$.
4. **predict**: kelas dengan probabilitas terbesar.

Untuk membuktikan implementasinya benar, hasilnya dibandingkan dengan `KNeighborsClassifier` dari scikit-learn:
""")
code("""
import inspect
print(inspect.getsource(KNNScratch.predict_proba))
""")
code("""
from sklearn.neighbors import KNeighborsClassifier
A_, B_ = prep_knn.transform(Xtr), prep_knn.transform(Xte)
rows = []
for k in [1, 3, 5, 15, 27, 31]:
    for w in ["uniform", "distance"]:
        ours = KNNScratch(k, w).fit(A_, ytr); ref = KNeighborsClassifier(k, weights=w, algorithm="brute").fit(A_, ytr)
        rows.append({"k": k, "weights": w, "prediksi identik": f"{(ours.predict(B_) == ref.predict(B_)).sum()}/{len(B_)}",
                     "selisih proba maks": np.abs(ours.predict_proba(B_) - ref.predict_proba(B_)).max()})
pd.DataFrame(rows)
""")

md("""
## 5. Tuning hyperparameter

* **Decision Tree** (CART, scikit-learn): `max_depth` 3–8, `min_samples_leaf` 5/10/20, `criterion` gini/entropy → 36 kombinasi.
* **K-NN** (buatan sendiri): `n_neighbors` 3, 5, …, 31, `weights` uniform/distance → 30 kombinasi.
* Grid search dengan **5-fold stratified CV**. **Fold yang sama** dipakai untuk kedua model agar perbandingannya adil.
* Metrik pemilihan: **PR-AUC** (*average precision*). Alasannya, PR-AUC tidak bergantung pada threshold, karena threshold baru disetel di langkah 6.
""")
code("""
gs_dt = M.tune(P.make_dt_pipeline(), C.DT_GRID, Xtr, ytr)
gs_knn = M.tune(P.make_knn_pipeline(), C.KNN_GRID, Xtr, ytr)
best = {"Decision Tree": gs_dt.best_estimator_, "K-NN": gs_knn.best_estimator_}
for n, gs in [("Decision Tree", gs_dt), ("K-NN", gs_knn)]:
    i = gs.best_index_
    print(f"{n}: {gs.best_params_}\\n   PR-AUC validasi {gs.best_score_:.4f} ± {gs.cv_results_['std_test_score'][i]:.4f}"
          f" | latih {gs.cv_results_['mean_train_score'][i]:.4f}")
""")
code("""
# 5 kombinasi teratas Decision Tree: perhatikan selisih skornya jauh lebih kecil dari std
top = pd.DataFrame(gs_dt.cv_results_).sort_values("rank_test_score")[["params","mean_test_score","std_test_score"]].head(5)
top
""")
md("""
**Catatan.** Selisih PR-AUC antara kombinasi teratas hanya sekitar 0,001–0,005, sedangkan std antar-fold sekitar 0,03. Artinya beberapa konfigurasi pohon praktis setara, dan pilihan "terbaik" bisa bergeser bila fold-nya berubah. Inilah alasan stabilitas diuji lagi dengan repeated CV di langkah 13.

PR-AUC latih K-NN bernilai 1,000 karena pada `weights="distance"` setiap data latih menjadi tetangga dirinya sendiri dengan jarak 0. Karena itu, kinerja K-NN dinilai dari skor validasi.
""")

md("""
## 6. Penyetelan threshold berorientasi recall (inti penelitian)

Model menghasilkan **probabilitas**. Kelas ditentukan oleh threshold *t*: pasien diprediksi sakit jika probabilitas ≥ *t*. Nilai bawaannya *t* = 0,5.

Dalam skrining, **false negative** (pasien sakit dinyatakan sehat) jauh lebih berbahaya daripada false positive. Karena itu threshold disetel supaya **recall ≥ 0,90**.

Prosedurnya:
1. Hitung **probabilitas out-of-fold** untuk setiap data latih: setiap pasien diprediksi oleh model yang tidak melihat pasien itu saat dilatih (5-fold). Hasilnya adalah estimasi jujur tanpa menyentuh data uji.
2. Untuk setiap *t* = 0,01 … 0,99, hitung recall dan precision.
3. Pilih ***t* terbesar** yang masih memenuhi recall ≥ 0,90. Threshold terbesar memberi false positive paling sedikit.
4. Jika tidak ada *t* yang mencapai target, pilih *t* dengan F2 tertinggi (F2 lebih mementingkan recall).
""")
code("""
print(inspect.getsource(M.select_threshold))
""")
code("""
thr, tabs = {}, {}
for n, pipe in best.items():
    oof = M.oof_proba(pipe, Xtr, ytr)
    t, tab, rule = M.select_threshold(ytr, oof)
    thr[n], tabs[n] = t, tab
    e05, et = E.evaluate(ytr, oof, 0.5), E.evaluate(ytr, oof, t)
    print(f"{n}: t = {t:.2f} ({rule}) | recall OOF {e05['recall']:.3f} -> {et['recall']:.3f}, "
          f"FN {e05['FN']} -> {et['FN']}, precision {e05['precision']:.3f} -> {et['precision']:.3f}")
display(tabs["Decision Tree"].query("0.35 <= threshold <= 0.55"))
plots.threshold_curves(tabs, thr); display(Image(C.FIG_DIR / "fig03_kurva_threshold.png", width=850))
""")

md("""
## 7. Evaluasi pada data uji (dibuka satu kali)

| Skenario | Model | Threshold | Fungsi |
|---|---|---|---|
| S1 | Decision Tree | 0,50 | baseline |
| S2 | Decision Tree | hasil penyetelan | **model usulan** |
| S3 | K-NN | 0,50 | pembanding |
| S4 | K-NN | hasil penyetelan | pembanding dengan perlakuan sama |

Rumus: Recall = TP/(TP+FN), Precision = TP/(TP+FP), Specificity = TN/(TN+FP), F2 = 5PR/(4P+R).
""")
code("""
proba = {n: p.predict_proba(Xte)[:, 1] for n, p in best.items()}
scen = {"S1 · DT · 0,50": ("Decision Tree", .5), "S2 · DT · disetel": ("Decision Tree", thr["Decision Tree"]),
        "S3 · K-NN · 0,50": ("K-NN", .5), "S4 · K-NN · disetel": ("K-NN", thr["K-NN"])}
res = {s: E.evaluate(yte, proba[m], t) for s, (m, t) in scen.items()}
display(pd.DataFrame(res).T)
plots.confusion_matrices(res); plots.roc_pr(yte, proba)
display(Image(C.FIG_DIR / "fig04_confusion_matrix.png", width=900)); display(Image(C.FIG_DIR / "fig05_roc_pr.png", width=750))
""")

md("""
## 8. Uji McNemar

Apakah perbedaan dua model pada **pasien yang sama** signifikan secara statistik? McNemar hanya melihat kasus yang diprediksi berbeda:
*b* = benar oleh A tetapi salah oleh B, dan *c* = salah oleh A tetapi benar oleh B. Karena *b + c* kecil, dipakai **uji eksak (binomial)**. Jika *p* < 0,05, perbedaannya signifikan.
""")
code("""
pred = {s: (proba[m] >= t).astype(int) for s, (m, t) in scen.items()}
pd.DataFrame({
    "S1 vs S2 (efek threshold DT)": E.mcnemar(yte, pred["S1 · DT · 0,50"], pred["S2 · DT · disetel"]),
    "S3 vs S4 (efek threshold K-NN)": E.mcnemar(yte, pred["S3 · K-NN · 0,50"], pred["S4 · K-NN · disetel"]),
    "S2 vs S4 (DT vs K-NN)": E.mcnemar(yte, pred["S2 · DT · disetel"], pred["S4 · K-NN · disetel"]),
}).T
""")

md("""
## 9. Overfitting

Overfitting terlihat dari jarak antara skor latih dan skor validasi atau uji. Kurva kompleksitas menunjukkan perubahan skor ketika model dibuat makin kompleks: `max_depth` untuk DT, dan *k* untuk K-NN (*k* kecil berarti lebih kompleks).
""")
code("""
from sklearn.metrics import average_precision_score as ap
pd.DataFrame([{"model": n, "PR-AUC latih": ap(ytr, best[n].predict_proba(Xtr)[:, 1]),
               "PR-AUC validasi (CV)": (gs_dt if n == "Decision Tree" else gs_knn).best_score_,
               "PR-AUC uji": ap(yte, proba[n])} for n in best])
""")
code("""
depth = A.complexity_curve(best["Decision Tree"], "model__max_depth", list(range(1, 16)), Xtr, ytr)
kcur = A.complexity_curve(best["K-NN"], "model__n_neighbors", list(range(1, 52, 2)), Xtr, ytr)
plots.complexity({"Decision Tree: max_depth": (depth, gs_dt.best_params_["model__max_depth"], "max_depth"),
                  "K-NN: k": (kcur, gs_knn.best_params_["model__n_neighbors"], "k")})
display(Image(C.FIG_DIR / "fig06_kurva_kompleksitas.png", width=850))
""")
md("""
Pada Decision Tree, skor validasi naik sampai kedalaman 6 lalu sedikit turun, sementara skor latih terus naik. Celah latih–validasi yang melebar setelah titik itu yang merupakan tanda awal overfitting. Celahnya tidak meledak karena `min_samples_leaf = 20` ikut membatasi pertumbuhan pohon. Pada K-NN, *k* kecil (misalnya 1) jelas overfitting: validasinya rendah.
""")

md("""
## 10. Analisis kesalahan: siapa pasien sakit yang terlewat?

Profil pasien false negative (FN) dibandingkan dengan pasien sakit yang tertangkap (TP) pada model usulan S2.
""")
code("""
raw_te = raw.loc[Xte.index]
prof, nfn, ntp = A.error_profile(Xte, yte, pred["S2 · DT · disetel"], raw_te)
print(f"S2: {nfn} pasien sakit terlewat, {ntp} tertangkap")
display(prof)
display(A.fn_cases(Xte, yte, proba["Decision Tree"], pred["S2 · DT · disetel"]))
""")
md("""
Pasien yang terlewat cenderung **tidak menunjukkan pola klasik**: lebih jarang bernyeri dada ASY, lebih jarang angina saat olahraga, lebih banyak ST_Slope *Up*, MaxHR lebih tinggi, dan Oldpeak lebih rendah. Model belajar dari pola dominan, sehingga pasien sakit dengan gejala atipikal paling mudah terlewat. Ini menjadi batasan penting untuk penggunaan sebagai alat skrining.
""")
code("""
fn2 = set(Xte.index[(yte == 1) & (pred["S2 · DT · disetel"] == 0)])
fn4 = set(Xte.index[(yte == 1) & (pred["S4 · K-NN · disetel"] == 0)])
print(f"FN DT = {len(fn2)}, FN K-NN = {len(fn4)}, terlewat oleh KEDUA model = {len(fn2 & fn4)}")
""")

md("""
## 11. Potensi bias: jenis kelamin

Dataset didominasi laki-laki (79%), dan proporsi sakit pada perempuan jauh lebih rendah (25,9% vs 63,2%). Kinerja model per kelompok perlu dicek.

Data uji hanya berisi sedikit pasien perempuan yang sakit, sehingga recall per kelompok juga dihitung dari **gabungan 25 fold repeated CV** (langkah 13) agar sampelnya lebih besar.
""")
code("""
pd.concat([A.group_metrics(yte, pred[s], Xte["Sex"]).assign(skenario=s) for s in ["S2 · DT · disetel", "S4 · K-NN · disetel"]])
""")

md("""
## 12. Interpretasi Decision Tree

Keunggulan utama Decision Tree adalah aturan keputusannya bisa dibaca tenaga kesehatan. Hasil ini juga dibandingkan dengan temuan EDA (langkah 1).
""")
code("""
print(A.tree_rules(best["Decision Tree"]))
agg, _ = A.feature_importance(best["Decision Tree"])
display(agg)
plots.tree_plot(best["Decision Tree"]); plots.importance(agg)
display(Image(C.FIG_DIR / "fig07_pohon_keputusan.png", width=1000)); display(Image(C.FIG_DIR / "fig08_feature_importance.png", width=550))
""")
md("""
Fitur terpenting pohon (ST_Slope, ChestPainType) **sejalan dengan EDA**, karena keduanya memiliki Cramér's V tertinggi. Pohon juga hampir tidak memakai ExerciseAngina walaupun asosiasinya tinggi di EDA. Penyebabnya, informasi ExerciseAngina sudah banyak tercakup oleh ST_Slope dan ChestPainType.
""")

md("""
## 13. Stabilitas: repeated stratified 5×5 CV

Satu split data uji hanya berisi 102 pasien sakit, sehingga satu pasien setara dengan ±1% recall. Untuk melihat apakah hasilnya stabil, seluruh prosedur (pilih threshold dari OOF bagian latih, lalu uji pada bagian uji) diulang pada **25 fold** (5-fold × 5 pengulangan dengan pengacakan berbeda).

⏱️ Sekitar 30 detik.
""")
code("""
X_all, y_all = data.split_xy(df)
rep, pooled = A.repeated_cv(best, X_all, y_all)
display(A.summarize_repeated(rep))
print("Persentase fold yang mencapai recall ≥ 0,90 (threshold disetel):")
print(rep[rep.threshold_mode == "disetel"].groupby("model").recall.apply(lambda s: (s >= .9).mean()))
sex_cv = A.pooled_group_metrics(pooled); display(sex_cv)
plots.recall_by_sex(sex_cv); display(Image(C.FIG_DIR / "fig09_recall_per_jenis_kelamin.png", width=650))
""")

md("""
## 14. Eksperimen tambahan

**(a) Indikator data hilang.** Karena Cholesterol = 0 berkaitan kuat dengan penyakit jantung, imputasi median bisa menghapus informasi itu. Pada eksperimen ini ditambahkan kolom biner "Cholesterol hilang" sebelum imputasi, lalu hasilnya dibandingkan dengan model utama.

**(b) Reduksi dimensi (PCA) pada K-NN.** Panduan proyek meminta seleksi/ekstraksi fitur bila relevan. PCA diuji dengan berbagai jumlah komponen setelah standardisasi.
""")
code("""
rows = []
for n, make, grid in [("Decision Tree", P.make_dt_pipeline, C.DT_GRID), ("K-NN", P.make_knn_pipeline, C.KNN_GRID)]:
    g = M.tune(make(add_missing_indicator=True), grid, Xtr, ytr)
    t, _, _ = M.select_threshold(ytr, M.oof_proba(g.best_estimator_, Xtr, ytr))
    m = E.evaluate(yte, g.best_estimator_.predict_proba(Xte)[:, 1], t)
    rows.append({"model": n + " + indikator", "PR-AUC val": g.best_score_, **{k: m[k] for k in ["threshold","recall","precision","FN","FP"]}})
    base = res["S2 · DT · disetel" if n == "Decision Tree" else "S4 · K-NN · disetel"]
    rows.append({"model": n + " (utama)", "PR-AUC val": (gs_dt if n == "Decision Tree" else gs_knn).best_score_,
                 **{k: base[k] for k in ["threshold","recall","precision","FN","FP"]}})
pd.DataFrame(rows)
""")
code("""
pca = A.pca_experiment(best["K-NN"], Xtr, ytr)
display(pca)
plots.pca_plot(pca); display(Image(C.FIG_DIR / "fig10_pca_knn.png", width=600))
""")
md("""
PCA dengan 15 komponen sudah identik dengan tanpa PCA. Penyebabnya, one-hot encoding membuat 5 kolom saling bergantung linear (jumlah kolom one-hot tiap fitur kategorikal selalu 1), sehingga 20 kolom hanya memuat informasi berdimensi 15. Menurunkan dimensi di bawah 8 komponen jelas menurunkan PR-AUC, dan waktu komputasi tidak berubah berarti karena datanya kecil. Kesimpulannya, **reduksi dimensi tidak diperlukan** untuk dataset ini.

---
Seluruh angka di atas juga disimpan oleh `python main.py` ke `results/` (tabel CSV, grafik PNG, `ringkasan_hasil.md`).
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, "notebooks/prediksi_penyakit_jantung.ipynb")
print("ok")
