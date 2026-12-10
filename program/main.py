"""Menjalankan seluruh eksperimen end-to-end.

    python main.py            # eksperimen lengkap (± 1-3 menit)
    python main.py --quick    # tanpa repeated CV & PCA (lebih cepat)

Keluaran:
    results/tables/*.csv        tabel untuk artikel
    results/figures/*.png       grafik untuk artikel
    results/hasil.json          seluruh angka utama (mesin-baca)
    results/ringkasan_hasil.md  ringkasan yang bisa langsung dibaca
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier

from src import analysis as A
from src import config as C
from src import data, eda
from src import evaluation as E
from src import modeling as M
from src import plots
from src import preprocessing as P

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 160)


def strip(params):
    return {k.replace("model__", ""): v for k, v in params.items()}


def fmt(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def run(quick=False):
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = {}

    # ------------------------------------------------------------ 1. EDA
    print("[1/9] Eksplorasi data")
    raw = data.load_raw()
    df = data.clean(raw)
    out["eda"] = eda.summary(raw)
    assoc = eda.association_table(df)
    assoc.to_csv(C.TABLE_DIR / "eda_asosiasi_fitur.csv", index=False)
    plots.flow_diagram()
    plots.eda_figures(raw, assoc)

    # ---------------------------------------------------------- 2. Split
    print("[2/9] Split 80:20 stratifikasi")
    Xtr, Xte, ytr, yte = data.train_test(df)
    raw_te = raw.loc[Xte.index]
    out["split"] = {"n_latih": len(Xtr), "n_uji": len(Xte),
                    "uji_sakit": int(yte.sum()), "uji_normal": int((yte == 0).sum()),
                    "n_fitur_setelah_prapemrosesan": int(
                        P.make_preprocessor(scale=False).fit(Xtr).transform(Xtr).shape[1])}

    # --------------------------------------------------------- 3. Tuning
    print("[3/9] Grid search 5-fold CV (PR-AUC)")
    specs = {"Decision Tree": (P.make_dt_pipeline(), C.DT_GRID),
             "K-NN": (P.make_knn_pipeline(), C.KNN_GRID)}
    best, tuning_rows = {}, []
    for name, (pipe, grid) in specs.items():
        gs = M.tune(pipe, grid, Xtr, ytr)
        i = gs.best_index_
        best[name] = gs.best_estimator_
        tuning_rows.append({
            "model": name, "parameter_terbaik": strip(gs.best_params_),
            "pr_auc_validasi": gs.cv_results_["mean_test_score"][i],
            "pr_auc_validasi_std": gs.cv_results_["std_test_score"][i],
            "pr_auc_latih": gs.cv_results_["mean_train_score"][i],
            "kombinasi_diuji": len(gs.cv_results_["params"]),
        })
        cvr = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score",
                                            "mean_train_score", "rank_test_score"]]
        cvr["params"] = cvr["params"].map(strip)
        cvr.sort_values("rank_test_score").to_csv(
            C.TABLE_DIR / f"grid_search_{name.replace(' ', '_').lower()}.csv", index=False)
    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(C.TABLE_DIR / "tuning_hyperparameter.csv", index=False)
    out["tuning"] = tuning.assign(parameter_terbaik=tuning.parameter_terbaik.astype(str)).to_dict("records")

    # ------------------------------------------- 4. Verifikasi K-NN scratch
    print("[4/9] Verifikasi K-NN buatan sendiri vs scikit-learn")
    ver = []
    prep = best["K-NN"].named_steps["prep"]
    for k in [1, 3, 5, 15, best["K-NN"].named_steps["model"].n_neighbors, 31]:
        for w in ["uniform", "distance"]:
            for tr, va in M.make_cv().split(Xtr, ytr):
                pr = clone(prep).fit(Xtr.iloc[tr])
                A_, B_ = pr.transform(Xtr.iloc[tr]), pr.transform(Xtr.iloc[va])
                ours = P.KNNScratch(k, w).fit(A_, ytr.iloc[tr])
                ref = KNeighborsClassifier(k, weights=w, algorithm="brute").fit(A_, ytr.iloc[tr])
                ver.append({"k": k, "weights": w,
                            "prediksi_identik": int((ours.predict(B_) == ref.predict(B_)).sum()),
                            "n": len(va),
                            "selisih_proba_maks": float(np.abs(ours.predict_proba(B_) - ref.predict_proba(B_)).max())})
    ver = pd.DataFrame(ver).groupby(["k", "weights"]).agg(
        prediksi_identik=("prediksi_identik", "sum"), n=("n", "sum"),
        selisih_proba_maks=("selisih_proba_maks", "max")).reset_index()
    ver.to_csv(C.TABLE_DIR / "verifikasi_knn_scratch.csv", index=False)
    out["verifikasi_knn"] = {"semua_identik": bool((ver.prediksi_identik == ver.n).all()),
                             "selisih_proba_maks": float(ver.selisih_proba_maks.max())}

    # ---------------------------------- 5. OOF + penyetelan threshold
    print("[5/9] Probabilitas out-of-fold dan penyetelan threshold")
    thr, tabs, oof_info = {}, {}, {}
    for name, pipe in best.items():
        oof = M.oof_proba(pipe, Xtr, ytr)
        t, tab, rule = M.select_threshold(ytr, oof)
        thr[name], tabs[name] = t, tab
        e05, et = E.evaluate(ytr, oof, 0.5), E.evaluate(ytr, oof, t)
        oof_info[name] = {"threshold": t, "aturan": rule, "n_proba_unik": int(len(np.unique(oof))),
                          "oof_recall_0.5": e05["recall"], "oof_precision_0.5": e05["precision"],
                          "oof_FN_0.5": e05["FN"], "oof_recall_t": et["recall"],
                          "oof_precision_t": et["precision"], "oof_FN_t": et["FN"]}
        tab.to_csv(C.TABLE_DIR / f"threshold_{name.replace(' ', '_').lower()}.csv", index=False)
    out["threshold"] = oof_info
    plots.threshold_curves(tabs, thr)

    # ----------------------------------------- 6. Evaluasi data uji S1–S4
    print("[6/9] Evaluasi satu kali pada data uji (S1–S4)")
    proba = {n: p.predict_proba(Xte)[:, 1] for n, p in best.items()}
    scen = {"S1 · DT · 0,50": ("Decision Tree", 0.5), "S2 · DT · disetel": ("Decision Tree", thr["Decision Tree"]),
            "S3 · K-NN · 0,50": ("K-NN", 0.5), "S4 · K-NN · disetel": ("K-NN", thr["K-NN"])}
    res = {s: E.evaluate(yte, proba[m], t) for s, (m, t) in scen.items()}
    test_tab = pd.DataFrame(res).T
    test_tab.index.name = "skenario"
    test_tab.to_csv(C.TABLE_DIR / "hasil_data_uji_S1_S4.csv")
    out["uji"] = {k: {kk: (float(vv) if not isinstance(vv, int) else vv) for kk, vv in v.items()}
                  for k, v in res.items()}
    plots.confusion_matrices(res)
    plots.roc_pr(yte, proba)

    pred = {s: (proba[m] >= t).astype(int) for s, (m, t) in scen.items()}
    mc = {"S1 vs S2 (efek threshold DT)": E.mcnemar(yte, pred["S1 · DT · 0,50"], pred["S2 · DT · disetel"]),
          "S3 vs S4 (efek threshold K-NN)": E.mcnemar(yte, pred["S3 · K-NN · 0,50"], pred["S4 · K-NN · disetel"]),
          "S2 vs S4 (DT vs K-NN)": E.mcnemar(yte, pred["S2 · DT · disetel"], pred["S4 · K-NN · disetel"])}
    pd.DataFrame(mc).T.to_csv(C.TABLE_DIR / "uji_mcnemar.csv")
    out["mcnemar"] = mc

    # ----------------------------------------------- 7. Overfitting
    print("[7/9] Analisis overfitting")
    dt_p = strip({k: v for k, v in best["Decision Tree"].get_params().items() if k.startswith("model__")})
    knn_p = strip({k: v for k, v in best["K-NN"].get_params().items() if k.startswith("model__")})
    depth = A.complexity_curve(best["Decision Tree"], "model__max_depth", list(range(1, 16)) + [None], Xtr, ytr)
    depth["nilai"] = depth["nilai"].fillna(20)  # None (tanpa batas) digambar di x=20
    kcurve = A.complexity_curve(best["K-NN"], "model__n_neighbors", list(range(1, 52, 2)), Xtr, ytr)
    depth.to_csv(C.TABLE_DIR / "kurva_max_depth.csv", index=False)
    kcurve.to_csv(C.TABLE_DIR / "kurva_k_knn.csv", index=False)
    plots.complexity({"Decision Tree: max_depth (20 = tanpa batas)": (depth, dt_p["max_depth"], "max_depth"),
                      f"K-NN: k (weights = {knn_p['weights']})": (kcurve, knn_p["n_neighbors"], "k")})
    from sklearn.metrics import average_precision_score as ap
    overfit = pd.DataFrame([{
        "model": n,
        "pr_auc_latih_insample": ap(ytr, best[n].predict_proba(Xtr)[:, 1]),
        "pr_auc_validasi_cv": tuning.set_index("model").loc[n, "pr_auc_validasi"],
        "pr_auc_uji": ap(yte, proba[n]),
    } for n in best])
    overfit.to_csv(C.TABLE_DIR / "overfitting_latih_validasi_uji.csv", index=False)
    out["overfitting"] = overfit.to_dict("records")

    # ------------------------------- 8. Kesalahan, bias, interpretasi
    print("[8/9] Analisis kesalahan, bias, dan interpretasi pohon")
    prof, nfn, ntp = A.error_profile(Xte, yte, pred["S2 · DT · disetel"], raw_te)
    prof.to_csv(C.TABLE_DIR / "profil_fn_vs_tp_S2.csv", index=False)
    A.fn_cases(Xte, yte, proba["Decision Tree"], pred["S2 · DT · disetel"]).to_csv(
        C.TABLE_DIR / "daftar_pasien_fn_S2.csv")
    prof4, nfn4, _ = A.error_profile(Xte, yte, pred["S4 · K-NN · disetel"], raw_te)
    prof4.to_csv(C.TABLE_DIR / "profil_fn_vs_tp_S4.csv", index=False)
    fn2 = set(Xte.index[(yte == 1) & (pred["S2 · DT · disetel"] == 0)])
    fn4 = set(Xte.index[(yte == 1) & (pred["S4 · K-NN · disetel"] == 0)])
    out["kesalahan"] = {"FN_S2": nfn, "FN_S4": nfn4, "FN_keduanya": len(fn2 & fn4),
                        "FN_hanya_DT": len(fn2 - fn4), "FN_hanya_KNN": len(fn4 - fn2)}

    sex_test = pd.concat([
        A.group_metrics(yte, pred[s], Xte["Sex"]).assign(skenario=s) for s in ["S2 · DT · disetel", "S4 · K-NN · disetel"]])
    sex_test.to_csv(C.TABLE_DIR / "bias_jenis_kelamin_data_uji.csv", index=False)
    out["bias_uji"] = sex_test.to_dict("records")

    dt_final = best["Decision Tree"]
    (C.RESULTS_DIR / "aturan_decision_tree.txt").write_text(A.tree_rules(dt_final), encoding="utf-8")
    agg, _ = A.feature_importance(dt_final)
    agg.to_csv(C.TABLE_DIR / "feature_importance_dt.csv", index=False)
    out["feature_importance"] = agg.to_dict("records")
    plots.tree_plot(dt_final)
    plots.importance(agg)

    # ------------------------------ 9. Eksperimen tambahan & stabilitas
    print("[9/9] Eksperimen tambahan (chol_missing, PCA) dan repeated CV")
    extra = []
    for name, make, grid in [("Decision Tree", P.make_dt_pipeline, C.DT_GRID),
                             ("K-NN", P.make_knn_pipeline, C.KNN_GRID)]:
        gs = M.tune(make(add_missing_indicator=True), grid, Xtr, ytr)
        oof = M.oof_proba(gs.best_estimator_, Xtr, ytr)
        t, _, _ = M.select_threshold(ytr, oof)
        p = gs.best_estimator_.predict_proba(Xte)[:, 1]
        m = E.evaluate(yte, p, t)
        extra.append({"model": name + " + indikator data hilang", "parameter": strip(gs.best_params_),
                      "pr_auc_validasi": gs.best_score_, **m})
        base = res["S2 · DT · disetel" if name == "Decision Tree" else "S4 · K-NN · disetel"]
        extra.append({"model": name + " (utama)", "parameter": tuning.set_index("model").loc[name, "parameter_terbaik"],
                      "pr_auc_validasi": tuning.set_index("model").loc[name, "pr_auc_validasi"], **base})
    extra = pd.DataFrame(extra)
    extra.to_csv(C.TABLE_DIR / "eksperimen_indikator_cholesterol.csv", index=False)
    out["eksperimen_chol_missing"] = extra.assign(parameter=extra.parameter.astype(str)).to_dict("records")

    if not quick:
        pca = A.pca_experiment(best["K-NN"], Xtr, ytr)
        pca.to_csv(C.TABLE_DIR / "eksperimen_pca_knn.csv", index=False)
        plots.pca_plot(pca)
        out["pca"] = pca.assign(komponen=pca.komponen.astype(str)).to_dict("records")

        X_all, y_all = data.split_xy(df)
        rep, pooled = A.repeated_cv(best, X_all, y_all)
        rep.to_csv(C.TABLE_DIR / "repeated_cv_per_fold.csv", index=False)
        rsum = A.summarize_repeated(rep)
        rsum.to_csv(C.TABLE_DIR / "repeated_cv_ringkasan.csv", index=False)
        sex_cv = A.pooled_group_metrics(pooled)
        sex_cv.to_csv(C.TABLE_DIR / "bias_jenis_kelamin_repeated_cv.csv", index=False)
        plots.recall_by_sex(sex_cv)
        out["repeated_cv"] = rsum.to_dict("records")
        out["bias_repeated_cv"] = sex_cv.to_dict("records")
        hit = rep[rep.threshold_mode == "disetel"].groupby("model").recall.apply(lambda s: float((s >= C.TARGET_RECALL).mean()))
        out["repeated_cv_pct_fold_capai_target"] = hit.to_dict()

    (C.RESULTS_DIR / "hasil.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    write_summary(out, test_tab, tuning, quick)
    print("\nSelesai. Lihat results/ringkasan_hasil.md")
    return out


def write_summary(out, test_tab, tuning, quick):
    L = ["# Ringkasan Hasil Eksperimen", "",
         "_Dibuat otomatis oleh `main.py`. Angka di sini adalah sumber angka untuk artikel._", ""]
    e = out["eda"]
    L += ["## Data", f"- {e['n_pasien']} pasien, {e['n_fitur']} fitur, {e['n_sakit']} sakit ({e['pct_sakit']:.1%}); duplikat: {e['n_duplikat']}",
          f"- Cholesterol = 0: {e['cholesterol_nol']} pasien; proporsi sakit {e['pct_sakit_chol_nol']:.1%} vs {e['pct_sakit_chol_ada']:.1%} pada lainnya",
          f"- RestingBP = 0: {e['restingbp_nol']} pasien; laki-laki {e['pct_laki']:.1%}; proporsi sakit laki-laki {e['pct_sakit_laki']:.1%}, perempuan {e['pct_sakit_perempuan']:.1%}",
          f"- Split: {out['split']['n_latih']} latih / {out['split']['n_uji']} uji ({out['split']['uji_sakit']} sakit, {out['split']['uji_normal']} normal); {out['split']['n_fitur_setelah_prapemrosesan']} fitur setelah one-hot", ""]
    L += ["## Tuning hyperparameter (5-fold CV, PR-AUC)", "", "| Model | Parameter terbaik | PR-AUC validasi | PR-AUC latih |", "|---|---|---|---|"]
    for _, r in tuning.iterrows():
        L.append(f"| {r.model} | {r.parameter_terbaik} | {r.pr_auc_validasi:.4f} ± {r.pr_auc_validasi_std:.4f} | {r.pr_auc_latih:.4f} |")
    v = out["verifikasi_knn"]
    L += ["", f"Verifikasi K-NN buatan sendiri vs scikit-learn: semua prediksi identik = **{v['semua_identik']}**, selisih probabilitas maks = {v['selisih_proba_maks']:.1e}", ""]
    L += ["## Threshold terpilih (dari out-of-fold data latih)", ""]
    for n, t in out["threshold"].items():
        L.append(f"- {n}: t = {t['threshold']:.2f} ({t['aturan']}); recall OOF {t['oof_recall_0.5']:.3f} → {t['oof_recall_t']:.3f}, "
                 f"precision OOF {t['oof_precision_0.5']:.3f} → {t['oof_precision_t']:.3f}; {t['n_proba_unik']} nilai probabilitas unik")
    L += ["", "## Data uji (dibuka satu kali)", "", "| Skenario | t | Recall | Precision | Specificity | F2 | Akurasi | ROC-AUC | PR-AUC | TP | FN | FP | TN |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, r in test_tab.iterrows():
        L.append(f"| {s} | {r.threshold:.2f} | {r.recall:.3f} | {r.precision:.3f} | {r.specificity:.3f} | {r.f2:.3f} | {r.accuracy:.3f} | {r.roc_auc:.3f} | {r.pr_auc:.3f} | {int(r.TP)} | {int(r.FN)} | {int(r.FP)} | {int(r.TN)} |")
    L += ["", "## Uji McNemar (eksak)", ""]
    for k, m in out["mcnemar"].items():
        L.append(f"- {k}: b = {m['b_A_benar_B_salah']}, c = {m['c_A_salah_B_benar']}, p = {m['p_exact']:.3f}")
    L += ["", "## Overfitting (PR-AUC)", ""]
    for r in out["overfitting"]:
        L.append(f"- {r['model']}: latih {r['pr_auc_latih_insample']:.3f} | validasi {r['pr_auc_validasi_cv']:.3f} | uji {r['pr_auc_uji']:.3f}")
    k = out["kesalahan"]
    L += ["", "## Analisis kesalahan", f"- FN S2 (DT) = {k['FN_S2']}, FN S4 (K-NN) = {k['FN_S4']}, terlewat oleh keduanya = {k['FN_keduanya']}",
          "- Profil FN vs TP: lihat `tables/profil_fn_vs_tp_S2.csv`", ""]
    L += ["## Bias jenis kelamin (data uji)", ""]
    for r in out["bias_uji"]:
        L.append(f"- {r['skenario']} · {r['kelompok']}: n = {r['n']}, sakit = {r['n_sakit']}, recall = {r['recall']:.3f}, FN = {r['FN']}")
    L += ["", "## Feature importance Decision Tree", ""]
    for r in out["feature_importance"]:
        if r["importance"] > 0:
            L.append(f"- {r['fitur']}: {r['importance']:.3f}")
    L += ["", "## Eksperimen tambahan: indikator Cholesterol hilang (data uji, threshold disetel)", ""]
    for r in out["eksperimen_chol_missing"]:
        L.append(f"- {r['model']}: PR-AUC val {r['pr_auc_validasi']:.4f}, t = {r['threshold']:.2f}, recall {r['recall']:.3f}, precision {r['precision']:.3f}, FN {r['FN']}")
    if not quick:
        L += ["", "## Eksperimen PCA pada K-NN", ""]
        for r in out["pca"]:
            L.append(f"- {r['komponen']}: PR-AUC {r['pr_auc_cv']:.4f} ± {r['pr_auc_std']:.4f}, waktu {r['waktu_cv_detik']:.2f} s")
        L += ["", "## Repeated stratified 5×5 CV (rata-rata ± std, 25 fold)", "", "| Model | Threshold | t | Recall | Precision | Specificity | F2 | Akurasi | PR-AUC | FN |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in out["repeated_cv"]:
            L.append(f"| {r['model']} | {r['threshold_mode']} | {r['threshold']} | {r['recall']} | {r['precision']} | {r['specificity']} | {r['f2']} | {r['accuracy']} | {r['pr_auc']} | {r['FN']} |")
        L += ["", f"Persentase fold yang mencapai recall ≥ 0,90 (threshold disetel): {out['repeated_cv_pct_fold_capai_target']}", "",
              "## Bias jenis kelamin (gabungan 25 fold)", ""]
        for r in out["bias_repeated_cv"]:
            L.append(f"- {r['model']} · {r['threshold_mode']} · {r['kelompok']}: n = {r['n']}, sakit = {r['n_sakit']}, recall = {r['recall']:.3f}, precision = {r['precision']:.3f}")
    (C.RESULTS_DIR / "ringkasan_hasil.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="lewati repeated CV dan PCA")
    run(ap.parse_args().quick)
