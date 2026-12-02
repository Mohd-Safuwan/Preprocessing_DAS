from __future__ import annotations

import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--margin", type=float, default=1.0)
ARGS = ap.parse_args()
ROOT = os.path.abspath(ARGS.root)
if os.path.basename(ROOT) != "Results_rev1":
    raise SystemExit("refusing: --root must be the Results_rev1 folder")
os.environ["DAS_BENCH_RESULTS"] = ROOT
HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT = os.path.dirname(HERE)
if EXPERIMENT not in sys.path:
    sys.path.insert(0, EXPERIMENT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import das_bench as db
from das_bench import config as C
from das_bench import io_das as io

assert os.path.abspath(C.RESULTS_ROOT) == ROOT, C.RESULTS_ROOT


def odd_extend(x, left, right):
    parts = []
    if left > 0:
        parts.append(2 * x[..., :1] - x[..., left:0:-1])
    parts.append(x)
    if right > 0:
        parts.append(2 * x[..., -1:] - x[..., -2:-right - 2:-1])
    return np.concatenate(parts, axis=-1)


def corrected(read, s0, s1, n_total, fs, fs_out):
    q = fs / fs_out
    if abs(q - round(q)) > 1e-9:
        return io.resample_to(read(s0, s1), fs, fs_out, demean=True)
    q = int(round(q))
    want = int(round(ARGS.margin * fs)) // q * q
    a = min(want, s0 // q * q)
    b = max(0, min(want, (n_total - s1) // q * q))
    blk = read(s0 - a, s1 + b)
    if a < want or b < want:
        blk = odd_extend(blk, want - a, want - b)
    y = io.decimate_time(blk, q, demean=True)
    w = -(-(s1 - s0) // q)
    return y[:, want // q: want // q + w]


def brno_examples(n=3):
    cfg = db.get("Brno")
    out, seen = [], set()
    for rec in io.brno_recordings():
        if rec["cls"] in seen or len(out) >= n:
            continue
        seen.add(rec["cls"])
        meta = io.read_brno_meta(rec["path"])
        ann = io.read_brno_annotation(rec)
        s0, c0 = 0, 0
        if ann["curves"]:
            cur = ann["curves"][sorted(ann["curves"])[0]]
            s0 = int(cur["y"].min() * io.BRNO_MASK_BLOCK)
            c0 = int(max(0, cur["x"].mean() - cfg.n_channels / 2))
        dur = int(4 * meta["fs"])
        s1 = min(s0 + dur, meta["n_samples"])
        c1 = min(c0 + cfg.n_channels, meta["n_channels"])
        x = corrected(lambda a, b: io.read_brno_block(rec["path"], a, b, c0, c1),
                      s0, s1, meta["n_samples"], meta["fs"], cfg.cache_fs)
        out.append(dict(x=x, fs=cfg.cache_fs, dx=meta["dx"], class_name=rec["cls"],
                        name=rec["name"], path=rec["path"], n_events=len(ann["curves"])))
    return out[:max(n, 1) * 2]


def fin_whale_examples(n=3):
    cfg = db.get("Fin_Whale")
    conf = io.fin_whale_config()
    root = os.path.join(C.raw_dir("Fin_Whale"), "data")
    out = []
    for _, rec in conf.iterrows():
        p = os.path.join(root, str(rec["das_data_file"]).replace("/", os.sep))
        if not os.path.exists(p):
            continue
        m = io.read_fin_whale_meta(p)
        pos = np.asarray(m["positions"])
        ch = np.arange(0, m["n_channels"], 8)[:512]
        ns = int(min(m["n_samples"], 10 * m["fs"]))
        x = corrected(lambda a, b: io.read_fin_whale_block(p, m, ch, a, b),
                      0, ns, m["n_samples"], m["fs"], cfg.cache_fs)
        out.append(dict(x=x, fs=cfg.cache_fs, dx=float(np.median(np.diff(pos))) * 8,
                        class_name=str(rec["dataset"]), name=os.path.basename(p),
                        path=p, vendor=m["vendor"], native_fs=m["fs"]))
    return out[:max(n, 1) * 2]


def figure2(stores):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, (ds, st) in zip(axes.ravel(), stores.items()):
        cfg = st.cfg
        pos = st.manifest.index[st.manifest["class_name"].astype(str).isin(cfg.event_classes)]
        i = int(pos[len(pos) // 2]) if len(pos) else 0
        x = st.load([i])[0]
        db.viz.plot_time_channel(x, st.fs, cfg.dx_m, ax=ax,
                                 title="%s - %s" % (ds, st.manifest["class_name"].iloc[i]))
    fig.suptitle("Representative event windows, six DAS applications", y=1.01)
    fig.tight_layout()
    print("Figure 2:", db.viz.save(fig, "fig03_representative_signals", paper=True))
    plt.close(fig)


def figure3_and_frequency_table():
    examples = {}
    for ds in db.DATASET_KEYS:
        if ds == "Brno":
            examples[ds] = brno_examples(3)
        elif ds == "Fin_Whale":
            examples[ds] = fin_whale_examples(3)
        else:
            examples[ds] = db.explore.example_records(ds, n=3)
        print("  %-10s %d example recordings" % (ds, len(examples[ds])), flush=True)

    rows = []
    for ds in db.DATASET_KEYS:
        cfg = db.get(ds)
        for r in examples.get(ds, []):
            spec = db.explore.spectral_summary(r["x"], r["fs"])
            amp = db.explore.amplitude_summary(r["x"])
            rows.append(dict(dataset=ds, class_name=r["class_name"], name=r["name"][:36],
                             configured_band="%.3g-%.3g" % cfg.bandpass, **spec,
                             rms=amp["rms"], kurtosis=amp["kurtosis"],
                             n_nonfinite=amp["n_nonfinite"]))
    pd.DataFrame(rows).to_csv(os.path.join(db.cross_dir("tables"),
                                           "exp0_frequency_character.csv"), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for k, ds in enumerate(db.DATASET_KEYS):
        recs = examples.get(ds, [])
        if not recs:
            continue
        r = recs[0]
        db.viz.plot_psd(r["x"], r["fs"], ax=ax[0], label=ds, color=db.viz.PALETTE[k])
    ax[0].legend(fontsize=7)
    ax[0].set_title("Power spectral density across the six applications")
    for k, ds in enumerate(db.DATASET_KEYS):
        recs = examples.get(ds, [])
        if not recs:
            continue
        a = recs[0]["x"].ravel()
        a = a[np.isfinite(a)]
        a = a / (np.std(a) + 1e-12)
        ax[1].hist(a, bins=120, range=(-6, 6), histtype="step", density=True,
                   label=ds, color=db.viz.PALETTE[k])
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Amplitude / std")
    ax[1].set_ylabel("Density")
    ax[1].set_title("Amplitude distribution (standardised)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    print("Figure 3:", db.viz.save(fig, "fig04_frequency_characteristics", paper=True))
    plt.close(fig)


def amplitude_separability(stores):
    rows = []
    for ds, st in stores.items():
        auc = db.explore.amplitude_only_auc(st)
        sep = db.explore.separability_check(st)
        rows.append(dict(dataset=ds, amplitude_only_auc=round(auc, 4),
                         rms_ratio=round(float(sep["rms_ratio_to_min"].max()), 2)
                         if "rms_ratio_to_min" in sep else np.nan,
                         verdict=("amplitude-dominated" if auc > 0.9 else
                                  "partly amplitude-driven" if auc > 0.75 else
                                  "not amplitude-separable")))
    sepdf = pd.DataFrame(rows)
    sepdf.to_csv(os.path.join(db.cross_dir("tables"), "exp0_amplitude_separability.csv"),
                 index=False)
    print(sepdf.to_string(index=False))


def figure21():
    eff = pd.concat([pd.read_csv(os.path.join(C.results_dir(ds, "exp10_efficiency"),
                                              "efficiency.csv"))
                     for ds in db.DATASET_KEYS], ignore_index=True)
    pipe_cost = (eff[eff["component"].isin(["filter", "normalization"])]
                 .groupby(["dataset", "component", "code"])["seconds_per_window"]
                 .mean().reset_index())
    fil = pipe_cost[pipe_cost["component"] == "filter"].set_index(["dataset", "code"])
    nor = pipe_cost[pipe_cost["component"] == "normalization"].set_index(["dataset", "code"])
    rep = (eff[eff["component"] == "representation"]
           .set_index(["dataset", "code"])[["seconds_per_window", "storage_mb_per_1000"]])
    rows = []
    for ds in eff["dataset"].unique():
        for p in db.pipeline_codes():
            f, n = p.split("|")
            try:
                tf = float(fil.loc[(ds, f), "seconds_per_window"])
                tn = float(nor.loc[(ds, n), "seconds_per_window"])
                tr = float(rep.loc[(ds, C.SCREENING_REPRESENTATION), "seconds_per_window"])
            except KeyError:
                continue
            rows.append(dict(dataset=ds, pipeline=p, total_s_per_window=tf + tn + tr))
    t16 = pd.DataFrame(rows)
    exp1 = pd.concat([pd.read_csv(os.path.join(C.results_dir(ds, "exp1_screening"),
                                               "screening.csv"))
                      for ds in db.DATASET_KEYS], ignore_index=True)
    perf = db.aggregate(exp1, ["dataset", "pipeline"], "val_primary")
    merged = perf.merge(t16, on=["dataset", "pipeline"], how="inner")
    merged["rank"] = merged.groupby("dataset")["val_primary_mean"].rank(ascending=False)
    byp = (merged.groupby("pipeline")
           .agg(median_rank=("rank", "median"),
                total_s_per_window=("total_s_per_window", "mean")).reset_index())
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5))
    ax[0].scatter(byp["total_s_per_window"], byp["median_rank"], s=34, color=db.viz.PALETTE[0])
    for _, r in byp.iterrows():
        ax[0].annotate(r["pipeline"], (r["total_s_per_window"], r["median_rank"]),
                       fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax[0].set_xscale("log")
    ax[0].invert_yaxis()
    ax[0].set_xlabel("preprocessing cost per window [s, CPU]")
    ax[0].set_ylabel("median within-dataset rank (1 = best)")
    ax[0].set_title("Performance versus preprocessing cost")
    rc = eff[eff["component"] == "representation"].groupby("code")[
        ["seconds_per_window", "storage_mb_per_1000"]].mean().reset_index()
    ax[1].bar(rc["code"], rc["seconds_per_window"], color=db.viz.PALETTE[1])
    ax[1].set_ylabel("generation seconds per window")
    ax[1].set_yscale("log")
    ax2 = ax[1].twinx()
    ax2.plot(rc["code"], rc["storage_mb_per_1000"], "o-", color=db.viz.PALETTE[3])
    ax2.set_ylabel("storage MB per 1000 windows", color=db.viz.PALETTE[3])
    ax2.grid(False)
    ax[1].set_title("Representation cost and storage")
    fig.tight_layout()
    print("Figure 21:", db.viz.save(fig, "fig16_performance_vs_cost", paper=True))
    plt.close(fig)
    byp.sort_values("median_rank").to_csv(
        os.path.join(ROOT, "_rerun", "fig21_performance_vs_cost_points.csv"), index=False)


def main():
    db.setup_notebook(verbose=True)
    stores = {ds: db.WindowStore(ds) for ds in db.DATASET_KEYS if db.cache_exists(ds)}
    print("stores:", list(stores))
    figure2(stores)
    amplitude_separability(stores)
    figure3_and_frequency_table()
    figure21()


if __name__ == "__main__":
    main()
