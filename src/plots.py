"""Grafik untuk artikel. Semua disimpan sebagai PNG 200 dpi di results/figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.tree import plot_tree

from . import config as C

DT_COLOR, KNN_COLOR, GREY = "#2b6cb0", "#dd6b20", "#718096"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def flow_diagram():
    steps = ["1. Data mentah\n918 pasien, 11 fitur", "2. EDA &\npembersihan (0→NaN)",
             "3. Split 80:20\nstratifikasi", "4. Pipeline pra-\npemrosesan",
             "5. Tuning 5-fold CV\n(PR-AUC)", "6. Probabilitas\nout-of-fold",
             "7. Pilih threshold\n(recall ≥ 0,90)", "8. Latih ulang di\nseluruh data latih",
             "9. Evaluasi sekali\ndi data uji (S1–S4)"]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 5); ax.set_ylim(0, 2); ax.axis("off")
    pos = [(i, 1.35) for i in range(5)] + [(4 - i, 0.25) for i in range(4)]
    for i, ((x, y), s) in enumerate(zip(pos, steps)):
        color = "#ebf4ff" if i < 4 else ("#fffaf0" if i < 8 else "#f0fff4")
        ax.add_patch(FancyBboxPatch((x + 0.05, y), 0.85, 0.5, boxstyle="round,pad=0.02",
                                    fc=color, ec="#4a5568"))
        ax.text(x + 0.475, y + 0.25, s, ha="center", va="center", fontsize=8.5)
    for i in range(len(pos) - 1):
        (x1, y1), (x2, y2) = pos[i], pos[i + 1]
        if y1 == y2:
            sx, ex = (x1 + 0.9, x2 + 0.05) if x2 > x1 else (x1 + 0.05, x2 + 0.9)
            ax.annotate("", (ex, y2 + 0.25), (sx, y1 + 0.25), arrowprops=dict(arrowstyle="->"))
        else:
            ax.annotate("", (x2 + 0.475, y2 + 0.5), (x1 + 0.475, y1), arrowprops=dict(arrowstyle="->"))
    ax.text(2.5, 1.95, "Tahap 1–5: hanya data latih (kecuali split)   ·   data uji dibuka satu kali di tahap 9",
            ha="center", fontsize=8.5, color=GREY)
    return _save(fig, "fig01_alur_penelitian.png")


def eda_figures(raw, assoc):
    paths = []
    # distribusi kelas & proporsi sakit per fitur kategorikal
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    y = raw[C.TARGET]
    counts = y.value_counts().sort_index()
    axes[0, 0].bar(["Normal (0)", "Sakit (1)"], counts.values, color=[GREY, "#c53030"])
    for i, v in enumerate(counts.values):
        axes[0, 0].text(i, v + 5, f"{v} ({v/len(y):.1%})", ha="center")
    axes[0, 0].set_title("Distribusi kelas")
    for ax, col in zip(axes.flat[1:], C.CATEGORICAL):
        rate = raw.groupby(col)[C.TARGET].mean().sort_values()
        n = raw[col].value_counts()[rate.index]
        ax.barh([f"{k} (n={n[k]})" for k in rate.index], rate.values, color="#c53030", alpha=.8)
        ax.set_xlim(0, 1); ax.set_title(f"Proporsi sakit per {col}")
        ax.axvline(y.mean(), color=GREY, ls="--", lw=1)
    fig.tight_layout()
    paths.append(_save(fig, "fig02a_eda_kategorikal.png"))

    fig, axes = plt.subplots(1, 5, figsize=(14, 3))
    clean = raw.copy()
    clean.loc[clean.Cholesterol == 0, "Cholesterol"] = np.nan
    clean.loc[clean.RestingBP == 0, "RestingBP"] = np.nan
    for ax, col in zip(axes, C.NUMERIC):
        data = [clean.loc[y == k, col].dropna() for k in (0, 1)]
        bp = ax.boxplot(data, tick_labels=["Normal", "Sakit"], patch_artist=True, widths=.6)
        for patch, c in zip(bp["boxes"], [GREY, "#c53030"]):
            patch.set_facecolor(c); patch.set_alpha(.5)
        ax.set_title(col)
    fig.suptitle("Distribusi fitur numerik per kelas (nilai 0 mustahil dikeluarkan)", y=1.04)
    paths.append(_save(fig, "fig02b_eda_numerik.png"))

    fig, ax = plt.subplots(figsize=(6, 3.8))
    a = assoc.iloc[::-1]
    ax.barh(a.fitur, a.nilai, color=["#2f855a" if j == "numerik" else "#553c9a" for j in a.jenis])
    ax.set_xlabel("Kekuatan asosiasi dengan target")
    ax.set_title("Cramér's V (ungu) dan rank-biserial |r| (hijau)")
    paths.append(_save(fig, "fig02c_eda_asosiasi.png"))
    return paths


def threshold_curves(tabs: dict, chosen: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (name, tab) in zip(axes, tabs.items()):
        ax.plot(tab.threshold, tab.recall, label="Recall", color="#c53030")
        ax.plot(tab.threshold, tab.precision, label="Precision", color=DT_COLOR)
        ax.plot(tab.threshold, tab.f2, label="F2", color="#2f855a", ls="-.")
        ax.axhline(C.TARGET_RECALL, color=GREY, ls=":", lw=1)
        ax.axvline(0.5, color=GREY, ls="--", lw=1)
        ax.axvline(chosen[name], color="black", lw=1.2)
        ax.text(chosen[name], 0.03, f" t = {chosen[name]:.2f}", fontsize=9)
        ax.set_title(f"{name} (out-of-fold data latih)"); ax.set_xlabel("Threshold")
    axes[0].set_ylabel("Skor"); axes[0].legend(loc="lower left")
    return _save(fig, "fig03_kurva_threshold.png")


def confusion_matrices(results: dict):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, (name, m) in zip(axes, results.items()):
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(2):
            for j in range(2):
                lab = [["TN", "FP"], ["FN", "TP"]][i][j]
                ax.text(j, i, f"{lab}\n{cm[i, j]}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
        ax.set_xticks([0, 1], ["Normal", "Sakit"]); ax.set_yticks([0, 1], ["Normal", "Sakit"])
        ax.set_xlabel("Prediksi"); ax.set_title(f"{name}\nt = {m['threshold']:.2f}", fontsize=10)
    axes[0].set_ylabel("Aktual")
    return _save(fig, "fig04_confusion_matrix.png")


def roc_pr(y, probas: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for (name, p), c in zip(probas.items(), [DT_COLOR, KNN_COLOR]):
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=c, label=name)
        axes[1].plot(rc, pr, color=c, label=name)
    axes[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="Recall (TPR)", title="Kurva ROC (data uji)")
    axes[1].axvline(C.TARGET_RECALL, color=GREY, ls=":", lw=1)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Kurva Precision–Recall (data uji)")
    for ax in axes:
        ax.legend()
    return _save(fig, "fig05_roc_pr.png")


def complexity(curves: dict):
    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 3.6))
    for ax, (title, (df, chosen, xlabel)) in zip(np.atleast_1d(axes), curves.items()):
        ax.plot(df.nilai, df.latih, "o-", color=GREY, label="Latih")
        ax.plot(df.nilai, df.validasi, "o-", color=DT_COLOR, label="Validasi (5-fold)")
        ax.fill_between(df.nilai, df.validasi - df.validasi_std, df.validasi + df.validasi_std,
                        color=DT_COLOR, alpha=.15)
        ax.axvline(chosen, color="black", lw=1)
        ax.set(title=title, xlabel=xlabel, ylabel="PR-AUC"); ax.legend()
    return _save(fig, "fig06_kurva_kompleksitas.png")


def tree_plot(fitted_pipe, max_depth=3):
    names = list(fitted_pipe.named_steps["prep"].get_feature_names_out())
    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(fitted_pipe.named_steps["model"], feature_names=names, class_names=["Normal", "Sakit"],
              filled=True, rounded=True, max_depth=max_depth, fontsize=7, ax=ax, impurity=False,
              proportion=False)
    ax.set_title(f"Decision Tree final (ditampilkan sampai kedalaman {max_depth})")
    return _save(fig, "fig07_pohon_keputusan.png")


def importance(agg):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    a = agg[agg.importance > 0].iloc[::-1]
    ax.barh(a.fitur, a.importance, color=DT_COLOR)
    ax.set(xlabel="Feature importance (penurunan impurity)", title="Kepentingan fitur Decision Tree")
    return _save(fig, "fig08_feature_importance.png")


def recall_by_sex(df):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    d = df[df.threshold_mode == "disetel"]
    labels = list(d.model.unique())
    x = np.arange(len(labels)); w = .35
    for k, (sex, c) in enumerate([("M", DT_COLOR), ("F", "#b83280")]):
        vals = [d[(d.model == m) & (d.kelompok == sex)].recall.iloc[0] for m in labels]
        bars = ax.bar(x + (k - .5) * w, vals, w, color=c, label="Laki-laki" if sex == "M" else "Perempuan")
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.axhline(C.TARGET_RECALL, color=GREY, ls=":", lw=1)
    ax.set_xticks(x, labels); ax.set_ylim(0, 1.05); ax.set_ylabel("Recall")
    ax.set_title("Recall per jenis kelamin (gabungan 25 fold repeated CV, threshold disetel)")
    ax.legend(loc="lower right")
    return _save(fig, "fig09_recall_per_jenis_kelamin.png")


def pca_plot(df):
    d = df[df.varians_dijelaskan.notna()]
    full = df[df.varians_dijelaskan.isna()].pr_auc_cv.iloc[0]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.errorbar(d.komponen.astype(int), d.pr_auc_cv, yerr=d.pr_auc_std, fmt="o-", color=KNN_COLOR,
                capsize=3, label="K-NN + PCA")
    ax.axhline(full, color=GREY, ls="--", label="K-NN tanpa PCA (20 fitur)")
    ax2 = ax.twinx()
    ax2.plot(d.komponen.astype(int), d.varians_dijelaskan, "s:", color=GREY, alpha=.7)
    ax2.set_ylabel("Varians dijelaskan", color=GREY); ax2.set_ylim(0, 1.05)
    ax.set(xlabel="Jumlah komponen PCA", ylabel="PR-AUC validasi (5-fold)",
           title="Pengaruh reduksi dimensi (PCA) pada K-NN"); ax.legend(loc="lower right")
    return _save(fig, "fig10_pca_knn.png")
