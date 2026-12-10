"""Grafik berukuran satu kolom (±8,7 cm) untuk artikel format dua kolom (SANTIKA).

Jalankan SETELAH main.py (membaca tabel di results/tables):
    python make_article_figures.py
Keluaran: results/figures/artikel/gbr*.png
"""
import ast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from src import config as C

OUT = C.FIG_DIR / "artikel"
T = C.TABLE_DIR
W = 3.4  # inci, lebar satu kolom
DT, KNN, GREY, RED = "#1f4e8c", "#d9822b", "#6b7280", "#b91c1c"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def dec(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def comma_axis(ax, which="both", nd=1):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: dec(v, nd))
    if which in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
    if which in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)


def gbr_alur():
    steps = ["Data mentah\n918 pasien · 11 fitur", "EDA & pem-\nbersihan data",
             "Split stratifikasi\n80:20", "Pipeline pra-\npemrosesan",
             "Tuning 5-fold CV\n(PR-AUC)", "Probabilitas\nout-of-fold",
             "Pilih threshold\n(recall ≥ 0,90)", "Latih ulang\ndata latih", "Uji sekali\nS1–S4"]
    fig, ax = plt.subplots(figsize=(W, 2.15))
    ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.axis("off")
    order = [(0, 2), (1, 2), (2, 2), (2, 1), (1, 1), (0, 1), (0, 0), (1, 0), (2, 0)]
    colors = ["#e8eef8"] * 4 + ["#fdf1e3"] * 4 + ["#e6f4ea"]
    for i, ((c, r), s) in enumerate(zip(order, steps)):
        ax.add_patch(FancyBboxPatch((c + .06, r + .14), .88, .66, boxstyle="round,pad=0.015",
                                    fc=colors[i], ec="#374151", lw=.6))
        ax.text(c + .5, r + .47, f"{i+1}. {s}", ha="center", va="center", fontsize=6.4)
    for i in range(8):
        (c1, r1), (c2, r2) = order[i], order[i + 1]
        if r1 == r2:
            x1, x2 = (c1 + .94, c2 + .06) if c2 > c1 else (c1 + .06, c2 + .94)
            ax.annotate("", (x2, r2 + .47), (x1, r1 + .47), arrowprops=dict(arrowstyle="->", lw=.7))
        else:
            ax.annotate("", (c2 + .5, r2 + .80), (c1 + .5, r1 + .14), arrowprops=dict(arrowstyle="->", lw=.7))
    save(fig, "gbr1_alur.png")


def gbr_threshold():
    chosen = {"Decision Tree": .41, "K-NN": .46}
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.3), sharex=True)
    for ax, (name, f) in zip(axes, [("Decision Tree", "threshold_decision_tree.csv"), ("K-NN", "threshold_k-nn.csv")]):
        t = pd.read_csv(T / f)
        ax.plot(t.threshold, t.recall, color=RED, lw=1.1, label="Recall")
        ax.plot(t.threshold, t.precision, color=DT, lw=1.1, label="Precision")
        ax.plot(t.threshold, t.f2, color="#15803d", lw=1, ls="-.", label="F2")
        ax.axhline(.9, color=GREY, ls=":", lw=.7)
        ax.axvline(.5, color=GREY, ls="--", lw=.7)
        ax.axvline(chosen[name], color="black", lw=.9)
        ax.text(chosen[name] - .01, .05, f"t = {dec(chosen[name])}", ha="right", fontsize=6.8)
        ax.set_title(name, loc="left", fontsize=7.5); ax.set_ylim(0, 1.03); ax.set_ylabel("Skor")
        ax.set_yticks([0, .2, .4, .6, .8, 1.0]); comma_axis(ax)
    axes[0].legend(loc="upper right", bbox_to_anchor=(1, 1.22), ncol=3, frameon=False)
    axes[1].set_xlabel("Threshold")
    fig.tight_layout(h_pad=.6)
    save(fig, "gbr2_threshold.png")


def gbr_confusion():
    r = pd.read_csv(T / "hasil_data_uji_S1_S4.csv")
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.1))
    titles = ["S1 · DT · t = 0,50", "S2 · DT · t = 0,41", "S3 · K-NN · t = 0,50", "S4 · K-NN · t = 0,46"]
    for ax, (_, m), ti in zip(axes.flat, r.iterrows(), titles):
        cm = np.array([[m.TN, m.FP], [m.FN, m.TP]]).astype(int)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                lab = [["TN", "FP"], ["FN", "TP"]][i][j]
                ax.text(j, i, f"{lab} = {cm[i, j]}", ha="center", va="center", fontsize=7.5,
                        color="white" if cm[i, j] > 50 else "black", fontweight="bold" if lab == "FN" else None)
        ax.set_xticks([0, 1], ["Normal", "Sakit"]); ax.set_yticks([0, 1], ["Normal", "Sakit"])
        ax.set_title(ti, fontsize=7.5)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Prediksi")
    for ax in axes[:, 0]:
        ax.set_ylabel("Aktual")
    fig.tight_layout(h_pad=.8, w_pad=.6)
    save(fig, "gbr3_confusion.png")


def gbr_kompleksitas():
    d = pd.read_csv(T / "kurva_max_depth.csv")
    d = d[d.nilai <= 12]
    k = pd.read_csv(T / "kurva_k_knn.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75), sharey=True)
    for ax, df, best, xl, ti in [(axes[0], d, 6, "max_depth", "Decision Tree"), (axes[1], k, 21, "k", "K-NN (distance)")]:
        ax.plot(df.nilai, df.latih, "o-", ms=2.2, lw=.9, color=GREY, label="Latih")
        ax.plot(df.nilai, df.validasi, "o-", ms=2.2, lw=.9, color=DT, label="Validasi")
        ax.fill_between(df.nilai, df.validasi - df.validasi_std, df.validasi + df.validasi_std, color=DT, alpha=.13, lw=0)
        ax.axvline(best, color="black", lw=.7)
        ax.set_xlabel(xl); ax.set_title(ti, fontsize=7.5); comma_axis(ax, "y", 2)
    axes[0].set_ylabel("PR-AUC"); axes[0].legend(loc="lower right", frameon=False)
    axes[0].set_ylim(.76, 1.01)
    fig.tight_layout(w_pad=.5)
    save(fig, "gbr4_kompleksitas.png")


def gbr_importance():
    fi = pd.read_csv(T / "feature_importance_dt.csv").set_index("fitur").importance
    asc = pd.read_csv(T / "eda_asosiasi_fitur.csv").set_index("fitur").nilai
    feats = asc.sort_values().index
    y = np.arange(len(feats)); h = .38
    fig, ax = plt.subplots(figsize=(W, 2.3))
    ax.barh(y + h / 2, asc[feats], h, color="#9ca3af", label="Asosiasi EDA (Cramér's V / |r|)")
    ax.barh(y - h / 2, fi.reindex(feats).fillna(0), h, color=DT, label="Feature importance DT")
    ax.set_yticks(y, feats); ax.set_xlabel("Nilai"); comma_axis(ax, "x")
    ax.legend(loc="lower right", frameon=False)
    save(fig, "gbr5_importance.png")


def gbr_bias():
    b = pd.read_csv(T / "bias_jenis_kelamin_repeated_cv.csv")
    fig, ax = plt.subplots(figsize=(W, 1.85))
    groups = [("Decision Tree", "0,50"), ("Decision Tree", "disetel"), ("K-NN", "0,50"), ("K-NN", "disetel")]
    labels = ["DT\nt = 0,50", "DT\ndisetel", "K-NN\nt = 0,50", "K-NN\ndisetel"]
    x = np.arange(4); w = .36
    for i, (sex, col, lab) in enumerate([("M", DT, "Laki-laki"), ("F", "#be185d", "Perempuan")]):
        v = [b[(b.model == m) & (b.threshold_mode == t) & (b.kelompok == sex)].recall.iloc[0] for m, t in groups]
        bars = ax.bar(x + (i - .5) * w, v, w, color=col, label=lab)
        for bb, vv in zip(bars, v):
            ax.text(bb.get_x() + bb.get_width() / 2, vv + .01, dec(vv, 3), ha="center", fontsize=5.8)
    ax.axhline(.9, color=GREY, ls=":", lw=.7)
    ax.set_xticks(x, labels); ax.set_ylim(.6, 1.0); ax.set_ylabel("Recall"); comma_axis(ax, "y")
    ax.legend(loc="upper left", ncol=2, frameon=False)
    save(fig, "gbr6_bias.png")


if __name__ == "__main__":
    for f in [gbr_alur, gbr_threshold, gbr_confusion, gbr_kompleksitas, gbr_importance, gbr_bias]:
        f()
    print("Grafik artikel disimpan di", OUT)
