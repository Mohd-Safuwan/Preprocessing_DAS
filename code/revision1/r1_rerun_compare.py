from __future__ import annotations

import argparse
import io
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

DS = ["Utah_2024", "DAS_10", "Brno", "Xiamen", "Brienz", "Fin_Whale"]
FILTERS = ["F0", "F1", "F2", "F3", "F4"]
NORMS = ["N0", "N1", "N2", "N3", "N4", "N5"]
PIPES = ["%s|%s" % (f, n) for f in FILTERS for n in NORMS]

EXP_FILES = {
    "1 Screening": "exp1_screening/screening.csv",
    "2 Fixed-split protocols": "exp2_splits/splits.csv",
    "2 Grouped cross-validation": "exp2_splits/grouped_cv.csv",
    "3 Representation": "exp3_representation/representation.csv",
    "4 Model families": "exp4_models/models.csv",
    "8.1 Preprocessing transfer": "exp8_transfer/preprocessing_transfer.csv",
    "9 Ablation": "exp9_ablation/ablation.csv",
}


def rd(root, *parts):
    p = os.path.join(root, *parts)
    return pd.read_csv(p) if os.path.exists(p) else None


def f3(x, signed=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return ("%+.3f" if signed else "%.3f") % x


def screening(root):
    fr = []
    for ds in DS:
        d = rd(root, ds, "exp1_screening", "screening.csv")
        d["dataset"] = ds
        fr.append(d)
    e = pd.concat(fr, ignore_index=True)
    m = e.groupby(["pipeline", "dataset"])["val_primary"].mean().unstack("dataset")
    return m.reindex(PIPES)[DS], e


def exp1_facts(root, T):
    m, e = screening(root)
    med = m.median(axis=1, skipna=True).sort_values(ascending=False)
    top = med.head(10)
    tab = pd.DataFrame({"Brienz": m.loc[top.index, "Brienz"], "Brno": m.loc[top.index, "Brno"],
                        "DAS-10": m.loc[top.index, "DAS_10"], "Median": top})
    raw = pd.DataFrame({"Brienz": [m.loc["F0|N0", "Brienz"]], "Brno": [m.loc["F0|N0", "Brno"]],
                        "DAS-10": [m.loc["F0|N0", "DAS_10"]], "Median": [med["F0|N0"]]},
                       index=["F0|N0 (raw)"])
    T["Table 4 (screening, top 10 by median score)"] = pd.concat([tab, raw]).round(3)
    T["Screening grid, Brno and fin whale (mean val_primary over seeds)"] = pd.DataFrame(
        {"Brno": m["Brno"], "Fin_Whale": m["Fin_Whale"]}).round(3).T
    best = m.idxmax()
    T["Best screening pipeline per dataset"] = pd.DataFrame(
        {"best": best, "score": m.max(), "raw F0|N0": m.loc["F0|N0"]}).round(3)
    ok = e.dropna(subset=["val_primary"])
    yield "Table 4", "rank of raw F0|N0 by median score (of 30)", "26", str(list(med.index).index("F0|N0") + 1)
    yield "Table 4", "best pipeline by median, median", "F1|N2 0.852", "%s %.3f" % (top.index[0], top.iloc[0])
    yield "5.2 RQ2", "top-10 pipelines that use N0", "0", str(sum(p.endswith("N0") for p in top.index))
    yield "5.2 RQ2", "top-10 pipelines that use N2 or N3", "7", str(sum(p[-2:] in ("N2", "N3") for p in top.index))
    yield "5.1 / Lim.", "screening cells with a score (of 180)", "178", str(int(m.notna().sum().sum()))
    yield "A2", "screening runs with a score", "534", str(len(ok))
    yield "5.1 Table 5", "datasets whose best screening pipeline uses no filter", "4", str(sum(b.startswith("F0") for b in best))
    yield "5.1", "fin whale F1|N4 / F4|N4 screening score", "do not train", "%s / %s" % (
        f3(m.loc["F1|N4", "Fin_Whale"]), f3(m.loc["F4|N4", "Fin_Whale"]))
    for ds in ("Brno", "Fin_Whale"):
        yield "Table 10", "%s best screening pipeline" % ds, {"Brno": "F1|N2 0.790", "Fin_Whale": "F2|N3 0.606"}[ds], \
            "%s %.3f" % (best[ds], m[ds].max())
        yield "Table 10", "%s raw F0|N0 screening score" % ds, {"Brno": "0.694", "Fin_Whale": "n/a"}[ds], f3(m.loc["F0|N0", ds])


def preservation(root):
    t = rd(root, "_cross_dataset", "tables", "exp6_preservation_ranking.csv")
    if t is None:
        t = rd(root, "_paper", "tables", "table12_signal_preservation.csv")
    return t


def table5_facts(root, T):
    m, _ = screening(root)
    t = preservation(root)
    rows = []
    for ds in DS:
        for f in ["F1", "F2", "F3", "F4"]:
            nn = ["N1", "N2", "N3", "N4", "N5"]
            d = (m.loc[["%s|%s" % (f, n) for n in nn], ds].values
                 - m.loc[["F0|%s" % n for n in nn], ds].values)
            r = t[(t["dataset"] == ds) & (t["filter"] == f)].iloc[0]
            rows.append(dict(ds=ds, f=f, dscore=np.nanmean(d), n_norms=int(np.isfinite(d).sum()),
                             per_norm=d, snr=r["snr_improvement_db"], corr=r["waveform_corr"]))
    x = pd.DataFrame(rows)
    grid = x.pivot(index="ds", columns="f", values="dscore").reindex(DS)
    snr = x.pivot(index="ds", columns="f", values="snr").reindex(DS)
    out = pd.concat({"dscore": grid.round(3), "dSNR": snr.round(1)}, axis=1)
    T["Table 5 (filter effect: dscore averaged over N1-N5, dSNR from Exp 6)"] = out
    rs, ps = spearmanr(x["snr"], x["dscore"])
    rc, pc = spearmanr(x["corr"], x["dscore"])
    g = lambda ds, f: x[(x.ds == ds) & (x.f == f)].iloc[0]
    yield "5.1 Table 5", "cells with dscore > +0.005 (of 24)", "4", str(int((x.dscore > 0.005).sum()))
    yield "5.1 Table 5", "cells with dscore < -0.005 (of 24)", "12", str(int((x.dscore < -0.005).sum()))
    yield "5.1 Table 5", "Spearman rho (dSNR vs dscore), p", "0.31, 0.14", "%.2f, %.2f" % (rs, ps)
    yield "5.1 Table 5", "Spearman rho (waveform corr vs dscore), p", "0.24, 0.26", "%.2f, %.2f" % (rc, pc)
    for ds, paper in (("Brno", ["-0.019", "-0.020", "+0.014", "-0.031"]),
                      ("Fin_Whale", ["-0.027", "-0.003", "-0.014", "-0.029"])):
        for f, pv in zip(["F1", "F2", "F3", "F4"], paper):
            r = g(ds, f)
            yield "Table 5", "%s %s dscore (normalizers averaged)" % (ds, f), pv, "%s (%d)" % (f3(r.dscore, True), r.n_norms)
    b = g("Brno", "F1")
    yield "5.1 Table 5", "Brno F1: normalizers N1-N5 under which it raises the score", "4 of 5", \
        "%d of 5" % int((np.asarray(b.per_norm) > 0).sum())
    fw = g("Fin_Whale", "F1")
    yield "5.1", "fin whale F1: dSNR (dB) and dscore", "+34.8, -0.027", "%+.1f, %s" % (fw.snr, f3(fw.dscore, True))


def exp6_facts(root, T):
    t = preservation(root)
    mean = t.groupby("filter")[["waveform_corr", "snr_improvement_db"]].mean()
    T["Exp 6 means over datasets (Section 5.1)"] = mean.round(3)
    br = t[(t["dataset"] == "Brno") & (t["filter"] == "F1")].iloc[0]
    yield "5.1", "waveform corr F2 / F3 / F1 / F4 (mean over datasets)", "0.873 / 0.794 / 0.570 / 0.358", \
        " / ".join("%.3f" % mean.loc[f, "waveform_corr"] for f in ["F2", "F3", "F1", "F4"])
    yield "5.1", "SNR change F1 / F4 / F2 / F3 (dB, mean over datasets)", "+12.3 / +6.7 / -1.9 / -3.7", \
        " / ".join("%+.1f" % mean.loc[f, "snr_improvement_db"] for f in ["F1", "F4", "F2", "F3"])
    yield "5.1", "Brno F1 waveform corr, dSNR", "0.047, -10.7", "%.3f, %+.1f" % (br["waveform_corr"], br["snr_improvement_db"])
    yield "6 Disc.", "F4 waveform corr (mean over datasets)", "0.358", "%.3f" % mean.loc["F4", "waveform_corr"]


def exp2_facts(root, T):
    t7 = rd(root, "_paper", "tables", "table07_random_vs_group.csv")
    t8 = rd(root, "_paper", "tables", "table08_temporal_cross_session.csv")
    t6 = rd(root, "_paper", "tables", "table06_split_ratios.csv")
    ss = rd(root, "_cross_dataset", "tables", "exp2_split_sensitivity.csv")
    T["Table 6 (protocols)"] = t8.set_index("dataset")[
        ["group_aware", "random", "temporal", "cross_session", "grouped_cv"]].round(3)
    T["Random vs group-aware (table07)"] = t7.round(4)
    yield "5.3 / Abstract", "mean delta_split, relative inflation (mean delta / mean S_group)", "+0.052, +7.2%", \
        "%+.3f, %+.1f%%" % (t7["delta_split"].mean(), 100 * t7["delta_split"].mean() / t7["S_group"].mean())
    rel = t7.groupby("dataset")["relative_inflation_pct"].mean()
    yield "5.3", "dataset-mean relative inflation, Brno / Xiamen", "+29.5% / +13.4%", \
        "%+.1f%% / %+.1f%%" % (rel["Brno"], rel["Xiamen"])
    yield "5.3", "largest dataset-mean relative inflation", "Brno", rel.idxmax()
    w = t7.loc[t7["delta_split"].idxmax()]
    yield "5.3 / Abstract / HL3", "worst single case (dataset pipeline: group -> random, delta, rel)", \
        "Brno F0|N0: 0.631 -> 0.959, +0.328, +52.0%", "%s %s: %.3f -> %.3f, %+.3f, %+.1f%%" % (
            w["dataset"], w["pipeline"], w["S_group"], w["S_random"], w["delta_split"], w["relative_inflation_pct"])
    b = t8.set_index("dataset")
    for ds, paper in (("Brno", "0.612 -> 0.083 (-0.529)"), ("Fin_Whale", "0.663 -> 0.271 (-0.391)")):
        yield "5.3 / Abstract / HL4", "%s group-aware -> cross-session" % ds, paper, "%.3f -> %.3f (%+.3f)" % (
            b.loc[ds, "group_aware"], b.loc[ds, "cross_session"], b.loc[ds, "cross_session_delta"])
    yield "5.3", "Brno temporal delta", "-0.335", f3(b.loc["Brno", "temporal_delta"], True)
    for ds, paper in (("Fin_Whale", "F0|N3 0.717 -> 0.802"), ("Brienz", "F0|N2 0.931 -> 0.827"),
                      ("Xiamen", "F0|N1 0.901 -> 0.841")):
        s = t6[t6["dataset"] == ds].set_index("pipeline")
        p = s["R2_70_15_15"].idxmax()
        yield "5.3", "%s split ratio, best pipeline at 70-15-15: R1 -> R2 -> R3" % ds, paper, \
            "%s %.3f -> %.3f -> %.3f" % (p, s.loc[p, "R1_60_20_20"], s.loc[p, "R2_70_15_15"], s.loc[p, "R3_80_10_10"])
    med = ss.groupby("dataset")["split_sensitivity"].median()
    yield "5.3", "median SS_p Utah / DAS-10 / Xiamen / Brienz / Brno / fin whale", \
        "0.001 / 0.024 / 0.062 / 0.084 / 0.096 / 0.100", \
        " / ".join("%.3f" % med[d] for d in ["Utah_2024", "DAS_10", "Xiamen", "Brienz", "Brno", "Fin_Whale"])
    T["Split ratios (table06)"] = t6.round(3)


def exp3_facts(root, T):
    t9 = rd(root, "_paper", "tables", "table09_representation.csv")
    T["Representation (table09)"] = t9[["dataset", "representation", "test_primary_mean", "test_primary_std", "n_seeds"]].round(4)
    t9 = t9.copy()
    t9["rank"] = t9.groupby("dataset")["test_primary_mean"].rank(ascending=False)
    mr = t9.groupby("representation")["rank"].median()
    yield "5.4", "median within-dataset rank R2 / R1 / R4 / R3", "1.5 / 2.5 / 2.5 / 3.0", \
        " / ".join("%.1f" % mr[r] for r in ["R2", "R1", "R4", "R3"])
    win = t9.loc[t9.groupby("dataset")["test_primary_mean"].idxmax()].set_index("dataset")
    for ds, paper in (("Brno", "R2 0.623"), ("Fin_Whale", "R2 0.714")):
        yield "5.4", "%s best representation" % ds, paper, "%s %.3f" % (win.loc[ds, "representation"], win.loc[ds, "test_primary_mean"])
    it = rd(root, "_audit", "tables", "exp3_representation_interaction.csv")
    if it is not None:
        T["Representation x pipeline interaction (audit)"] = it
        ch = it.groupby("dataset")["best_representation"].agg(lambda s: "/".join(sorted(set(s))))
        moving = [d for d in DS if d in ch.index and "/" in ch[d]]
        yield "5.4", "datasets whose best representation changes with the pipeline", "DAS_10 (R3/R4), Xiamen (R1/R2/R3)", \
            ", ".join("%s (%s)" % (d, ch[d]) for d in moving) or "none"


def exp4_facts(root, T):
    t10 = rd(root, "_paper", "tables", "table10_model_sensitivity.csv")
    T["Model sensitivity (table10)"] = t10
    r = t10[(t10["dataset"] == "Brno") & (t10["pipeline_label"] == "raw_baseline")].iloc[0]
    yield "5.2 RQ2", "Brno raw: spiking vs 2-D CNN", "0.084 vs 0.631", "%.3f vs %.3f" % (r["snn"], r["cnn2d"])
    da = rd(root, "_audit", "tables", "exp4_descriptive_agreement.csv")
    if da is not None:
        T["Exp 4 descriptive agreement (audit)"] = da
        yield "5.5", "datasets where all four models pick the same arm", "0", str(int(da["all_models_agree"].sum()))
        yield "5.5", "dataset-model combinations where preprocessing beats raw", "22 of 24", "%d of %d" % (
            int(da["models_where_preproc_beats_raw"].sum()), int(da["n_models"].sum()))
    cv = rd(root, "_audit", "tables", "raw_baseline_convergence.csv")
    if cv is not None:
        fl = cv[cv["suspected_non_convergence"]]
        yield "5.2 RQ2", "raw baselines flagged as non-converging", "Brienz cnn2d, Brienz snn, Brno snn", \
            ", ".join("%s %s" % (a, b) for a, b in zip(fl["dataset"], fl["model"]))
    eb = rd(root, "_audit", "tables", "raw_baseline_extended_budget.csv")
    if eb is not None:
        T["Extended raw-baseline budget (audit)"] = eb.round(4)
        for _, r in eb.iterrows():
            yield "5.2 RQ2", "extended budget %s %s: raw -> extended (best epoch)" % (r["dataset"], r["model"]), \
                {"Brno snn": "0.084 -> 0.197", "Brienz cnn2d": "floor (best epoch 1)", "Brienz snn": "floor"}.get(
                    "%s %s" % (r["dataset"], r["model"]), ""), \
                "%.3f -> %.3f (%.1f)" % (r["raw_score"], r["extended_score"], r["best_epoch"])


def exp5_facts(root, T):
    rs = rd(root, "_cross_dataset", "tables", "exp5_robustness_summary.csv")
    T["Robustness summary (exp5)"] = rs.round(3)
    for ds, paper in (("Brno", "0.60-0.75"), ("Fin_Whale", "")):
        s = rs[rs["dataset"] == ds]
        yield "5.6", "%s four arms: relative degradation range" % ds, paper, "%.2f-%.2f" % (
            s["mean_rel_degradation"].min(), s["mean_rel_degradation"].max())
    for ds in ("Brno", "Fin_Whale"):
        s = rs[rs["dataset"] == ds]
        bc = s.loc[s["clean"].idxmax()]
        br = s.loc[s["mean_rel_degradation"].idxmin()]
        yield "5.6", "%s best clean / most robust pipeline" % ds, "", "%s %.3f / %s %.3f" % (
            bc["pipeline"], bc["clean"], br["pipeline"], br["mean_rel_degradation"])


def exp7_facts(root, T):
    t13 = rd(root, "_paper", "tables", "table13_cross_dataset_ranking.csv")
    c7 = rd(root, "_cross_dataset", "tables", "exp7_consistency.csv")
    t = t13.merge(c7[["pipeline", "n_improved", "n_degraded"]], on="pipeline", how="left")
    t = t.sort_values(["median_rank", "rank_variance"]).reset_index(drop=True)
    T["Table 7 (cross-dataset ranking, all pipelines)"] = t.round(2)
    yield "Table 7", "first by median rank (median, variance)", "F2|N3 (2.50, 99.44)", "%s (%.2f, %.2f)" % (
        t.loc[0, "pipeline"], t.loc[0, "median_rank"], t.loc[0, "rank_variance"])
    yield "Table 7", "top 7 by median rank", "F2|N3 F0|N3 F1|N3 F1|N2 F1|N1 F1|N4 F0|N2", " ".join(t["pipeline"].head(7))
    r = t[t["pipeline"] == "F2|N3"].iloc[0]
    yield "5.7", "F2|N3 rank on fin whale / Brno", "1 / 22", "%g / %g" % (r["Fin_Whale"], r["Brno"])
    lo = t.loc[t["rank_variance"].idxmin()]
    yield "5.7", "lowest rank variance (position by median rank)", "F1|N4 15.80 (9th... sixth row)", "%s %.2f (row %d)" % (
        lo["pipeline"], lo["rank_variance"], int(t.index[t["pipeline"] == lo["pipeline"]][0]) + 1)
    f14 = t[t["pipeline"] == "F1|N4"].iloc[0]
    yield "5.7", "F1|N4 median rank, variance", "9.00, 15.80", "%.2f, %.2f" % (f14["median_rank"], f14["rank_variance"])


def table8_facts(root, T):
    c = rd(root, "_revision1", "tables", "table6_confirmatory_3seed.csv")
    if c is None:
        return
    T["Table 8 (three-seed confirmatory)"] = c[["dataset", "pipeline", "diff", "lo", "hi", "p_holm_within_dataset",
                                                "n_test_groups", "evaluable", "significant"]].round(3)
    ev = c[c["evaluable"]]
    yield "5.7 Table 8", "significant of evaluable comparisons", "7 of 15", "%d of %d" % (int(ev["significant"].sum()), len(ev))
    neg = ev[ev["significant"] & (ev["diff"] < 0)]
    yield "5.7 Table 8", "significant negative comparisons", "Xiamen F3|N1 -0.062", ", ".join(
        "%s %s %+.3f" % (a, b, d) for a, b, d in zip(neg["dataset"], neg["pipeline"], neg["diff"])) or "none"
    for ds, paper in (("Brno", "-0.139 to -0.121, p_Holm 0.068 (none significant)"),
                      ("Fin_Whale", "+0.179 to +0.195 (all significant)")):
        s = c[c["dataset"] == ds]
        yield "5.7 Table 8", "%s range of diff, Holm p, significant" % ds, paper, "%+.3f to %+.3f, p_Holm %s, %d of %d" % (
            s["diff"].min(), s["diff"].max(), "/".join("%.3f" % p for p in s["p_holm_within_dataset"]),
            int(s["significant"].sum()), len(s))
    for name, paper in (("sensitivity_seed_averaged.csv", "10 of 15"), ("sensitivity_unstratified.csv", "6 of 15")):
        s = rd(root, "_revision1", "tables", name)
        if s is not None:
            e = s[s["evaluable"]]
            yield "5.7", "%s: significant of evaluable" % name[:-4], paper, "%d of %d" % (int(e["significant"].sum()), len(e))
    s0 = rd(root, "_revision1", "tables", "repro_seed0_original_procedure.csv")
    if s0 is not None:
        sig = s0[s0["p_holm_within_dataset"] < 0.05]
        yield "5.7", "seed 0 alone (original procedure): significant", "", ", ".join(
            "%s %s" % (a, b) for a, b in zip(sig["dataset"], sig["pipeline"]))
    cov = rd(root, "_revision1", "tables", "resample_class_coverage.csv")
    if cov is not None:
        cv = cov.set_index("dataset")["unstratified_resamples_missing_a_class"]
        yield "5.7", "unstratified resamples missing a class, Brno / Xiamen / fin whale", "83% / 28% / -", \
            "%.0f%% / %.0f%% / %.0f%%" % (100 * cv.get("Brno", np.nan), 100 * cv.get("Xiamen", np.nan),
                                         100 * cv.get("Fin_Whale", np.nan))


def exp8_facts(root, T):
    t14 = rd(root, "_paper", "tables", "table14_preprocessing_transfer.csv")
    T["Preprocessing transfer (table14)"] = t14.round(4)
    ptr = t14.set_index("dataset")["PTR"]
    near0 = ptr[(ptr.abs() <= 0.02)]
    yield "5.7", "PTR per dataset", "Brienz 0.017, Brno -0.057, DAS-10 0.000, fin whale 0.000, Utah 0.000, Xiamen 0.048", \
        ", ".join("%s %.3f" % (d, ptr[d]) for d in ptr.index)
    yield "5.7", "datasets with |PTR| <= 0.02; negative PTR", "4 (<= 0.017); Brno", "%d; %s" % (
        len(near0), ", ".join(ptr[ptr < 0].index) or "none")
    yield "5.7", "transferred pipeline per target", "Brienz/Brno F0|N3, others F2|N3", ", ".join(
        "%s %s" % (d, p) for d, p in zip(t14["dataset"], t14["transferred_pipeline"]))
    z = rd(root, "_audit", "tables", "zeroshot_source_vs_target.csv")
    if z is not None:
        a = z.groupby("target")[["source_heldout_roc_auc", "target_roc_auc"]].mean()
        a["interpretation"] = np.where(a["target_roc_auc"] < 0.4, "negative transfer",
                                       np.where(a["target_roc_auc"] <= 0.65, "poor transfer", "transfer"))
        T["Table 9 (zero-shot verification, ROC-AUC mean over seeds)"] = a.sort_values("target_roc_auc", ascending=False).round(3)
        yield "Table 9", "target ROC-AUC Brienz / Brno / Xiamen / fin whale / DAS-10 / Utah", \
            "0.622 / 0.544 / 0.489 / 0.373 / 0.301 / 0.067", \
            " / ".join("%.3f" % a.loc[d, "target_roc_auc"] for d in ["Brienz", "Brno", "Xiamen", "Fin_Whale", "DAS_10", "Utah_2024"])
        yield "Table 9", "source held-out ROC-AUC Brienz / Brno / Xiamen / fin whale / DAS-10 / Utah", \
            "0.952 / 0.951 / 0.919 / 0.968 / 0.953 / 0.939", \
            " / ".join("%.3f" % a.loc[d, "source_heldout_roc_auc"] for d in ["Brienz", "Brno", "Xiamen", "Fin_Whale", "DAS_10", "Utah_2024"])
        yield "Abstract / 5.7", "target ROC-AUC range; source range; targets below 0.5", "0.067-0.622; 0.92-0.97; 4", \
            "%.3f-%.3f; %.2f-%.2f; %d" % (a["target_roc_auc"].min(), a["target_roc_auc"].max(),
                                         a["source_heldout_roc_auc"].min(), a["source_heldout_roc_auc"].max(),
                                         int((a["target_roc_auc"] < 0.5).sum()))
    zs = rd(root, "_cross_dataset", "tables", "exp8_zeroshot.csv")
    fs = rd(root, "_cross_dataset", "tables", "exp8_fewshot.csv")
    if zs is not None:
        zm = zs.groupby("target")[["test_auprc", "test_roc_auc", "prevalence"]].mean()
        T["Zero-shot, notebook 10 (Figure 19 left, fraction 0)"] = zm.round(3)
        if z is not None:
            d = (zm["test_roc_auc"] - a["target_roc_auc"]).abs()
            yield "4.x transfer", "primary 85-15 run vs verification: max |diff| target ROC-AUC; below 0.5 in both", \
                "within 0.11; same four targets", "%.3f; primary %s / verification %s" % (
                    d.max(), ",".join(sorted(zm.index[zm["test_roc_auc"] < 0.5])),
                    ",".join(sorted(a.index[a["target_roc_auc"] < 0.5])))
    if fs is not None:
        g = fs.groupby(["target", "fraction"]).agg(auprc=("test_auprc", "mean"), n_groups=("n_groups", "mean"),
                                                   n=("seed", "size")).reset_index()
        T["Few-shot (Figure 19 left): mean test AUPRC by target and fraction"] = g.pivot(
            index="target", columns="fraction", values="auprc").round(3)
        T["Few-shot: groups per budget"] = g.pivot(index="target", columns="fraction", values="n_groups")
        p = g.set_index(["target", "fraction"])
        full = pd.MultiIndex.from_product([sorted(fs["target"].unique()), [0.01, 0.05, 0.1, 0.2]])
        miss = (3 - p["n"].reindex(full).fillna(0)).astype(int)
        miss = miss[miss > 0]
        yield "4.x few-shot", "skipped single-class draws (target fraction: n)", \
            "1%: Brno 3, Xiamen 3, fin whale 2, DAS-10 1", ", ".join("%s %g: %d" % (t, f, n) for (t, f), n in miss.items())
        yield "5.7 few-shot", "Utah 1% / DAS-10 1% AUPRC (groups)", "0.987 (6) / 0.795 (4)", "%.3f (%g) / %.3f (%g)" % (
            p.loc[("Utah_2024", 0.01), "auprc"], p.loc[("Utah_2024", 0.01), "n_groups"],
            p.loc[("DAS_10", 0.01), "auprc"], p.loc[("DAS_10", 0.01), "n_groups"])
        yield "5.7 few-shot", "Brno 20% AUPRC (groups)", "0.791 (82)", "%.3f (%g)" % (
            p.loc[("Brno", 0.2), "auprc"], p.loc[("Brno", 0.2), "n_groups"])
        yield "5.7 few-shot", "Brienz / fin whale 20% AUPRC", "0.531 / 0.514 (<= 0.53)", "%.3f / %.3f" % (
            p.loc[("Brienz", 0.2), "auprc"], p.loc[("Fin_Whale", 0.2), "auprc"])


def exp9_facts(root, T):
    ab = rd(root, "_paper", "tables", "table_ablation.csv")
    T["Ablation (table_ablation)"] = ab.round(4)
    a = ab.set_index("dataset")
    cf = a["contribution_filtering"]
    yield "Abstract / 5.8 / HL2", "max filtering contribution (dataset); negative on", "+0.028 (Brno); 5 of 6", \
        "%+.3f (%s); %d of 6" % (cf.max(), cf.idxmax(), int((cf < 0).sum()))
    yield "5.8", "normalization contribution Brienz / fin whale / Brno", "+0.737 / +0.207 / +0.131", \
        "%+.3f / %+.3f / %+.3f" % (a.loc["Brienz", "contribution_normalization"], a.loc["Fin_Whale", "contribution_normalization"],
                                   a.loc["Brno", "contribution_normalization"])
    yield "5.8", "representation contribution non-zero on (DAS-10 value)", "1 (+0.162)", "%d (%+.3f)" % (
        int((a["contribution_representation"].abs() > 0.0005).sum()), a.loc["DAS_10", "contribution_representation"])
    yield "5.8", "normalization contribution > +0.01 on (text: strongly positive)", "4", \
        str(int((a["contribution_normalization"] > 0.01).sum()))
    yield "5.8", "filtering contribution negative on (text: column negative)", "5", str(int((cf < 0).sum()))
    yield "Abstract", "max normalization contribution", "0.737", "%.3f (%s)" % (
        a["contribution_normalization"].max(), a["contribution_normalization"].idxmax())

    t17 = rd(root, "_paper", "tables", "table17_recommendations.csv")
    T["Table 10 (recommendations, table17)"] = t17[["dataset", "recommended_pipeline", "recommended_representation", "score",
                                                    "gain_over_raw", "most_robust_pipeline", "cost_s_per_window"]].round(4)
    r = t17.set_index("dataset")
    for ds, paper in (("Brno", "F1|N2 R2 0.790 +0.096 F1|N0 11.98 ms"), ("Fin_Whale", "F2|N3 R2 0.606 +0.146 F0|N0 7.86 ms")):
        x = r.loc[ds]
        yield "Table 10", "%s recommendation" % ds, paper, "%s %s %.3f %+.3f %s %.2f ms" % (
            x["recommended_pipeline"], x["recommended_representation"], x["score"], x["gain_over_raw"],
            x["most_robust_pipeline"], 1000 * x["cost_s_per_window"])
    yield "5.8 Table 10", "distinct recommended pipelines (of 6)", "5", str(r["recommended_pipeline"].nunique())
    yield "5.8 Table 10", "recommendations using F0", "4", str(int(r["recommended_pipeline"].str.startswith("F0").sum()))
    yield "5.8 Table 10", "datasets where the most robust = recommended", "0", str(
        int((r["recommended_pipeline"] == r["most_robust_pipeline"]).sum()))
    t8 = rd(root, "_paper", "tables", "table08_temporal_cross_session.csv").set_index("dataset")
    t7 = rd(root, "_paper", "tables", "table07_random_vs_group.csv")
    cs = -t8.loc["Brno", "cross_session_delta"]
    gain = r.loc["Brno", "gain_over_raw"]
    rnd = t7[t7["dataset"] == "Brno"]["delta_split"].max()
    yield "6 Disc. / Concl.", "Brno: cross-session loss / best-pipeline gain (ratio)", "0.529 / 0.096 (5.5x)", \
        "%.3f / %.3f (%.1fx)" % (cs, gain, cs / gain if gain else np.nan)
    yield "6 Disc.", "Brno: largest random-split inflation / gain (ratio)", "0.328 / 0.096 (3.4x)", \
        "%.3f / %.3f (%.1fx)" % (rnd, gain, rnd / gain if gain else np.nan)
    eff = rd(root, "_paper", "tables", "table16_efficiency.csv")
    if eff is not None and "preprocess_seconds_per_sample" in eff.columns:
        v = eff["preprocess_seconds_per_sample"]
        yield "5.8", "preprocessing cost range (s per window)", "0.0009-0.012", "%.4f-%.3f" % (v.min(), v.max())


def error_facts(root, T):
    e = rd(root, "_revision1", "tables", "error_summary.csv")
    if e is None:
        return
    cols = [c for c in ["dataset", "pipeline", "representation", "model", "metric", "score_mean", "score_sd",
                        "error_rate_mean", "systematic_share", "share_errors_in_worst_10pct_groups",
                        "mean_confidence_errors", "mean_confidence_correct"] if c in e.columns]
    T["Error analysis summary (error_summary)"] = e[cols].round(3)
    s = e.set_index("dataset")
    for ds, paper in (("Brno", "F1|N2 R2 0.647 +- 0.011"), ("Fin_Whale", "F2|N3 R2 0.748 +- 0.019")):
        if ds in s.index:
            x = s.loc[ds]
            yield "5.9", "%s recommended configuration, score" % ds, paper, "%s %s %.3f +- %.3f" % (
                x["pipeline"], x["representation"], x["score_mean"], x["score_sd"])
    yield "5.9", "mean confidence of errors / of correct predictions (range)", "0.45-0.87 / 0.60-1.00", "%.2f-%.2f / %.2f-%.2f" % (
        e["mean_confidence_errors"].min(), e["mean_confidence_errors"].max(),
        e["mean_confidence_correct"].min(), e["mean_confidence_correct"].max())


RERUN_DS = ("Brno", "Fin_Whale")


def compute_tables(sub_root, rev_root, T):
    rows, guard = [], []
    for exp, rel in EXP_FILES.items():
        for root, tag in ((sub_root, "submitted"), (rev_root, "rerun")):
            fr = []
            for ds in DS:
                d = rd(root, ds, *rel.split("/"))
                if d is not None:
                    d = d.copy()
                    d["ds"] = ds
                    fr.append(d)
            d = pd.concat(fr, ignore_index=True)
            g = d[d["train_seconds"] > 720]
            for (m, ds), n in g.groupby(["model", "ds"]).size().items():
                guard.append(dict(root=tag, experiment=exp, model=m, dataset=ds, runs=n))
            if tag == "submitted":
                sub_keys = set(d["run_key"]) if "run_key" in d.columns else set()
                rows.append(dict(experiment=exp, root=tag, part="all", runs=len(d),
                                 hours=d["total_seconds"].sum() / 3600, median_min=d["total_seconds"].median() / 60))
            else:
                new = d["ds"].isin(RERUN_DS)
                if "run_key" in d.columns:
                    new |= ~d["run_key"].isin(sub_keys)
                for part, dd in (("all", d), ("kept (T1000)", d[~new]), ("new (laptop)", d[new])):
                    rows.append(dict(experiment=exp, root=tag, part=part, runs=len(dd),
                                     hours=dd["total_seconds"].sum() / 3600,
                                     median_min=dd["total_seconds"].median() / 60 if len(dd) else np.nan))
    if guard:
        gt = pd.DataFrame(guard).groupby(["root", "model", "dataset"])["runs"].sum().unstack("root").fillna(0).astype(int)
        T["Runs that reached the 12-min guard (Section 4.3: 94 = 70 DAS-10 2-D CNN + 24 spiking)"] = gt
    ev = {}
    for root, tag in ((sub_root, "submitted"), (rev_root, "rerun")):
        ev[tag] = sum(len(rd(root, ds, "exp5_robustness", "robustness.csv")) for ds in DS)
    T["Corruption evaluations (Section 4.6: 1,476)"] = pd.Series(ev)
    c = pd.DataFrame(rows)
    T["Table A2 (logged wall-clock per experiment; rerun split into kept and new runs)"] = c.round(2)
    tot = c[c["part"] != "all"].groupby(["root", "part"])[["runs", "hours"]].sum()
    T["Table A2 totals"] = tot.round(2)


SECTIONS = [exp1_facts, table5_facts, exp6_facts, exp2_facts, exp3_facts, exp4_facts, exp5_facts,
            exp7_facts, table8_facts, exp8_facts, exp9_facts, error_facts]


def collect(root):
    facts, tables = [], {}
    for fn in SECTIONS:
        try:
            for sec, item, paper, val in fn(root, tables):
                facts.append(dict(section=sec, item=item, paper=paper, value=val))
        except Exception as exc:
            facts.append(dict(section=fn.__name__, item="ERROR", paper="", value="%s: %s" % (type(exc).__name__, exc)))
    return facts, tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submitted", default=os.path.join("..", "Results"))
    ap.add_argument("--rerun", default=os.path.join("..", "Results_rev1"))
    ap.add_argument("--out", default=os.path.join("..", "Results_rev1", "_rerun", "compare"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    fs, ts = collect(args.submitted)
    fr, tr = collect(args.rerun)
    sub = pd.DataFrame(fs)
    rev = pd.DataFrame(fr)
    key = ["section", "item"]
    both = sub.merge(rev.drop(columns="paper"), on=key, how="outer", suffixes=("_submitted", "_rerun"))
    both = both.rename(columns={"value_submitted": "submitted", "value_rerun": "rerun"})
    both["changed"] = both["submitted"].astype(str) != both["rerun"].astype(str)
    order = {(f["section"], f["item"]): i for i, f in enumerate(fs)}
    both["_o"] = [order.get((a, b), 10 ** 6) for a, b in zip(both["section"], both["item"])]
    both = both.sort_values("_o").drop(columns="_o")
    both.to_csv(os.path.join(args.out, "compare_facts.csv"), index=False)

    compute_tables(args.submitted, args.rerun, tr)

    buf = io.StringIO()
    buf.write("Submitted root: %s\nRerun root:     %s\n\n" % (os.path.abspath(args.submitted), os.path.abspath(args.rerun)))
    buf.write("=" * 100 + "\nFACTS (paper = value printed in the revised manuscript)\n" + "=" * 100 + "\n")
    for _, r in both.iterrows():
        buf.write("[%s] %s%s\n    paper: %s\n    submitted recomputed: %s\n    rerun: %s\n" % (
            r["section"], r["item"], "   <-- CHANGED" if r["changed"] else "", r["paper"], r["submitted"], r["rerun"]))
    for name in list(ts) + [k for k in tr if k not in ts]:
        buf.write("\n" + "=" * 100 + "\n%s\n" % name + "=" * 100 + "\n")
        if name in ts:
            buf.write("-- submitted\n%s\n" % ts[name].to_string())
        if name in tr:
            buf.write("-- rerun\n%s\n" % tr[name].to_string())
    with open(os.path.join(args.out, "compare_report.txt"), "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print("facts: %d (%d changed) -> %s" % (len(both), int(both["changed"].sum()), args.out))


if __name__ == "__main__":
    main()
