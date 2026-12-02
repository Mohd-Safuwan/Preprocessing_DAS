"""Revision 1: staged check of the ingest spike in the Brno and fin-whale caches."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT = os.path.dirname(HERE)
PROJECT = os.path.dirname(EXPERIMENT)
ORIG_RESULTS = os.path.join(PROJECT, "Results")
DEFAULT_OUT = os.path.join(ORIG_RESULTS, "_revision1", "ingest_fix")

DATASETS = ["Fin_Whale", "Brno"]
TOL = 1e-4


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("steps", nargs="+", choices=["rebuild", "check", "screen", "compare"])
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=None,
                    help="rebuild only the first N windows (dry run; needs --out)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--margin", type=float, default=0.0,
                    help="read this many seconds on each side of the window, downsample "
                         "the longer segment and cut the window out of it (files with an "
                         "integer downsampling ratio: all Brno files, the 200 Hz OOI "
                         "fin-whale file)")
    ap.add_argument("--report", default=None,
                    help="folder for the tables and figures of this script (default: --out)")
    return ap.parse_args()


ARGS = parse_args()
if ARGS.limit is not None and os.path.abspath(ARGS.out) == os.path.abspath(DEFAULT_OUT):
    sys.exit("--limit writes a partial cache; give a scratch --out")
os.environ["DAS_BENCH_RESULTS"] = os.path.abspath(ARGS.out)
if EXPERIMENT not in sys.path:
    sys.path.insert(0, EXPERIMENT)

import numpy as np
import pandas as pd

import das_bench as db
from das_bench import config as C
from das_bench import io_das as io
from das_bench import segment as seg
from das_bench.preprocess import apply_filter

OUT = os.path.abspath(ARGS.out)
assert os.path.abspath(C.RESULTS_ROOT) == OUT, (C.RESULTS_ROOT, OUT)
assert os.path.abspath(ORIG_RESULTS) != OUT
REPORT = os.path.abspath(ARGS.report) if ARGS.report else OUT
TABLES = os.path.join(REPORT, "tables")
FIGURES = os.path.join(REPORT, "figures")


def orig_cache(ds):
    d = os.path.join(ORIG_RESULTS, ds, "cache")
    X = np.load(os.path.join(d, "windows.npy"), mmap_mode="r")
    man = pd.read_csv(os.path.join(d, "manifest.csv"))
    with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    assert len(man) == X.shape[0], (ds, len(man), X.shape)
    return X, man, meta


def brno_reader():
    cfg = C.get("Brno")
    recs = io.brno_recordings()
    paths = {os.path.basename(r["path"]): r["path"] for r in recs}
    if len(paths) != len(recs):
        raise RuntimeError("Brno file names are not unique")
    win = int(round(cfg.win_sec * cfg.native_fs))
    n_samples = {}

    def read(row, margin_s=0.0):
        path = paths[row.source_file]
        s0, c0 = int(row.sample_start), int(row.ch_start)
        s1, c1 = s0 + win, c0 + cfg.n_channels
        if path not in n_samples:
            n_samples[path] = io.read_brno_meta(path)["n_samples"]
        q = cfg.native_fs / cfg.cache_fs
        if margin_s <= 0 or abs(q - round(q)) > 1e-9 or s1 > n_samples[path]:
            return dict(blk=io.read_brno_block(path, s0, s1, c0, c1), fs=cfg.native_fs,
                        left=0, right=0, real_left=0, real_right=0)
        q = int(round(q))
        want = int(round(margin_s * cfg.native_fs)) // q * q
        a = min(want, s0 // q * q)
        b = min(want, (n_samples[path] - s1) // q * q)
        blk = io.read_brno_block(path, s0 - a, s1 + b, c0, c1)
        if a < want or b < want:
            blk = odd_extend(blk, want - a, want - b)
        return dict(blk=blk, fs=cfg.native_fs, left=want // q, right=want // q,
                    real_left=a // q, real_right=b // q)
    return read


def fin_whale_reader():
    cfg = C.get("Fin_Whale")
    conf = io.fin_whale_config()
    root = os.path.join(C.raw_dir("Fin_Whale"), "data")
    files = {}
    for _, rec in conf.iterrows():
        ann = pd.read_csv(os.path.join(root, str(rec["annotation_file"]).replace("/", os.sep)))
        c_start, c_stop, c_step = seg._parse_channel_spec(rec["selected_channels_m"])
        for _, a in ann.iterrows():
            path = os.path.join(root, str(a["File"]).replace("/", os.sep))
            name = os.path.basename(path)
            if not os.path.exists(path) or name in files:
                continue
            meta = io.read_fin_whale_meta(path)
            pos = np.asarray(meta["positions"], dtype=np.float64)
            i0 = int(np.searchsorted(pos, c_start))
            i1 = int(min(np.searchsorted(pos, c_stop), meta["n_channels"] - 1))
            if i1 <= i0:
                i0, i1 = 0, meta["n_channels"] - 1
            files[name] = (path, meta, np.arange(i0, i1 + 1, c_step, dtype=np.int64))

    def read(row, margin_s=0.0):
        path, meta, ch_all = files[row.source_file]
        c = int(np.searchsorted(ch_all, int(row.ch_start)))
        if c >= len(ch_all) or ch_all[c] != int(row.ch_start):
            raise RuntimeError("channel %d not on the %s grid" % (row.ch_start, row.source_file))
        ch = ch_all[c:c + cfg.n_channels]
        s0 = int(row.sample_start)
        s1 = s0 + int(round(cfg.win_sec * meta["fs"]))
        q = meta["fs"] / cfg.cache_fs
        if margin_s <= 0 or abs(q - round(q)) > 1e-9:
            return dict(blk=io.read_fin_whale_block(path, meta, ch, s0, s1), fs=meta["fs"],
                        left=0, right=0, real_left=0, real_right=0)
        q = int(round(q))
        want = int(round(margin_s * meta["fs"])) // q * q
        a = min(want, s0 // q * q)
        b = min(want, (meta["n_samples"] - s1) // q * q)
        blk = io.read_fin_whale_block(path, meta, ch, s0 - a, s1 + b)
        if a < want or b < want:
            blk = odd_extend(blk, want - a, want - b)
        return dict(blk=blk, fs=meta["fs"], left=want // q, right=want // q,
                    real_left=a // q, real_right=b // q)
    return read


def odd_extend(x, left, right):
    parts = []
    if left > 0:
        parts.append(2 * x[..., :1] - x[..., left:0:-1])
    parts.append(x)
    if right > 0:
        parts.append(2 * x[..., -1:] - x[..., -2:-right - 2:-1])
    return np.concatenate(parts, axis=-1)


READERS = {"Brno": brno_reader, "Fin_Whale": fin_whale_reader}


def fit_window(cfg, x):
    x = seg._fit_samples(seg._fit_channels(x, cfg.n_channels), cfg.win_samples)
    x = np.asarray(x, dtype=np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def to_window(cfg, blk, fs_native, demean):
    return fit_window(cfg, io.resample_to(blk, fs_native, cfg.cache_fs, demean=demean))


def rebuild(ds, limit=None):
    cfg = C.get(ds)
    X0, man, meta0 = orig_cache(ds)
    n = len(man) if limit is None else min(limit, len(man))
    out_dir = C.cache_dir(ds)
    assert os.path.abspath(out_dir).startswith(OUT), out_dir
    read = READERS[ds]()
    part = os.path.join(out_dir, "windows.partial.npy")
    Y = np.lib.format.open_memmap(part, mode="w+", dtype=np.float32,
                                  shape=(n,) + tuple(X0.shape[1:]))
    rows, t0 = [], time.perf_counter()
    inner = slice(cfg.win_samples // 10, cfg.win_samples - cfg.win_samples // 10)
    for i, row in enumerate(man.iloc[:n].itertuples(index=False)):
        r = read(row, ARGS.margin)
        blk, fs_nat, left, right = r["blk"], r["fs"], r["left"], r["right"]
        q = int(round(fs_nat / cfg.cache_fs)) if (left or right) else 1
        w_nat = blk.shape[-1] - (left + right) * q
        win_blk = blk[:, left * q:left * q + w_nat]
        old = to_window(cfg, win_blk, fs_nat, demean=False)
        dc = to_window(cfg, win_blk, fs_nat, demean=True)
        if left or right:
            y = io.resample_to(blk, fs_nat, cfg.cache_fs, demean=True)
            new = fit_window(cfg, y[:, left:left + w_nat // q])
        else:
            new = dc
        ref = np.asarray(X0[i], dtype=np.float32)
        scale = float(np.abs(ref).max()) or 1.0
        dscale = float(np.abs(dc[:, inner]).max()) or 1.0
        rows.append(dict(window_id=i, old_ingest_vs_cache=float(np.abs(old - ref).max()) / scale,
                         fixed_vs_cache=float(np.abs(new - ref).max()) / scale,
                         margin_s=left / cfg.cache_fs,
                         real_margin_left_s=r["real_left"] / cfg.cache_fs,
                         real_margin_right_s=r["real_right"] / cfg.cache_fs,
                         interior_vs_demean_only=float(np.abs(new[:, inner] - dc[:, inner]).max())
                         / dscale))
        if rows[-1]["old_ingest_vs_cache"] > TOL:
            Y.flush()
            del Y
            os.remove(part)
            raise RuntimeError("%s window %d: the old ingest does not reproduce the original "
                               "cache (relative difference %.2e); nothing written"
                               % (ds, i, rows[-1]["old_ingest_vs_cache"]))
        Y[i] = new
        if (i + 1) % 100 == 0 or i + 1 == n:
            print("  %s rebuilt %d/%d windows (%.1f min)"
                  % (ds, i + 1, n, (time.perf_counter() - t0) / 60), flush=True)
    Y.flush()
    del Y
    os.replace(part, os.path.join(out_dir, "windows.npy"))
    man.iloc[:n].to_csv(os.path.join(out_dir, "manifest.csv"), index=False)
    meta = dict(meta0)
    note = ("Rebuilt for revision 1 (revision1/r1_ingest_fix.py): the windows of the original "
            "cache, in the same order, downsampled with demean=True (each channel's mean "
            "removed before the anti-aliasing filter and added back after it).")
    if ARGS.margin > 0:
        note += (" Windows of files with an integer downsampling ratio were read with %.1f s "
                 "margins on each side (point reflection where the file ends), downsampled "
                 "as one segment, and cut out afterwards." % ARGS.margin)
    meta.update(n_windows=int(n), ingest_fix=note,
                source_cache=os.path.join(ORIG_RESULTS, ds, "cache"))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    v = pd.DataFrame(rows)
    os.makedirs(TABLES, exist_ok=True)
    v.to_csv(os.path.join(TABLES, "rebuild_validation_%s.csv" % ds), index=False)
    print("%s: %d windows rebuilt in %.1f min. Old ingest vs original cache: max relative "
          "difference %.2e (all windows reproduced). Fixed vs original: median %.3g, max %.3g."
          % (ds, n, (time.perf_counter() - t0) / 60, v.old_ingest_vs_cache.max(),
             v.fixed_vs_cache.median(), v.fixed_vs_cache.max()), flush=True)
    used = v.margin_s > 0
    if used.any():
        refl = used & ((v.real_margin_left_s < v.margin_s - 1e-9)
                       | (v.real_margin_right_s < v.margin_s - 1e-9))
        print("%s margins: %d windows cut from a downsampled segment with %.1f s margins; "
              "%d of them at a file edge, where the missing margin is a reflection. "
              "Interior vs demean-only: max relative difference %.2e"
              % (ds, used.sum(), ARGS.margin, refl.sum(),
                 v.loc[used, "interior_vs_demean_only"].max()), flush=True)


def edge_stats(x, fs, edge_frac=0.05):
    T = x.shape[-1]
    m = max(1, int(round(edge_frac * T)))
    xc = x - np.median(x[..., m:T - m], axis=-1, keepdims=True)
    sd = x[..., m:T - m].std(axis=-1) + 1e-12
    first = np.median(np.abs(xc[..., 0]) / sd, axis=-1)
    last = np.median(np.abs(xc[..., -1]) / sd, axis=-1)
    e = (xc - xc.mean(axis=-1, keepdims=True)) ** 2
    e = e.mean(axis=1)
    share = (e[:, :m].sum(1) + e[:, -m:].sum(1)) / e.sum(1)
    prof = e / e.sum(1, keepdims=True)
    return first, last, share, prof


def check(datasets, chunk=64):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_window, profiles = [], {}
    for ds in datasets:
        cfg = C.get(ds)
        X0, man, _ = orig_cache(ds)
        X1 = np.load(os.path.join(C.cache_dir(ds), "windows.npy"), mmap_mode="r")
        n = X1.shape[0]
        fs = float(cfg.cache_fs)
        for cache, X in (("original", X0), ("rebuilt", X1)):
            for filt in ("F0", "F1"):
                acc = dict(first=[], last=[], share=[], prof=[])
                for s in range(0, n, chunk):
                    x = np.asarray(X[s:min(s + chunk, n)], dtype=np.float32)
                    if filt == "F1":
                        x = apply_filter(x, "F1", cfg, fs)
                    f_, l_, sh, pr = edge_stats(np.asarray(x, dtype=np.float64), fs)
                    acc["first"].append(f_); acc["last"].append(l_)
                    acc["share"].append(sh); acc["prof"].append(pr.sum(0))
                profiles[(ds, cache, filt)] = np.sum(acc["prof"], axis=0) / n
                per_window.append(pd.DataFrame(dict(
                    dataset=ds, cache=cache, filter=filt, window_id=np.arange(n),
                    source_file=man["source_file"].to_numpy()[:n],
                    spike_first_sd=np.concatenate(acc["first"]),
                    spike_last_sd=np.concatenate(acc["last"]),
                    edge_share=np.concatenate(acc["share"]))))
    w = pd.concat(per_window, ignore_index=True)
    os.makedirs(TABLES, exist_ok=True)
    w.to_csv(os.path.join(TABLES, "edge_check_per_window.csv"), index=False)

    def summarise(g):
        return pd.Series(dict(n_windows=len(g),
                              spike_first_sample_sd=g.spike_first_sd.median(),
                              spike_last_sample_sd=g.spike_last_sd.median(),
                              edge_energy_share_median=g.edge_share.median(),
                              edge_energy_share_p90=g.edge_share.quantile(0.9)))
    t = w.groupby(["dataset", "cache", "filter"], sort=False).apply(summarise).reset_index()
    t.to_csv(os.path.join(TABLES, "edge_check.csv"), index=False)
    b = (w.groupby(["dataset", "source_file", "filter", "cache"], sort=False)
         .apply(summarise).reset_index())
    b.to_csv(os.path.join(TABLES, "edge_check_by_file.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20,
                           "display.max_colwidth", 28):
        print("(edge share: share of de-meaned energy in the outer 5% at each end; "
              "0.10 for a stationary signal)")
        print(t.round(3).to_string(index=False))
        print()
        print(b[b["filter"] == "F0"].round(3).to_string(index=False))

    os.makedirs(FIGURES, exist_ok=True)
    fig, axes = plt.subplots(len(datasets), 2, figsize=(9, 2.8 * len(datasets)), squeeze=False)
    colours = {"original": "#C2410C", "rebuilt": "#1D4ED8"}
    for r, ds in enumerate(datasets):
        fs = float(C.get(ds).cache_fs)
        for c, filt in enumerate(("F0", "F1")):
            ax = axes[r][c]
            for cache in ("original", "rebuilt"):
                p = profiles[(ds, cache, filt)]
                ax.semilogy(np.arange(len(p)) / fs, p, lw=1.2, color=colours[cache],
                            label="%s cache" % cache)
            ax.set_title("%s, %s" % (ds.replace("_", " "),
                                     "raw" if filt == "F0" else "after the F1 bandpass"),
                         fontsize=9)
            ax.set_xlabel("time in window (s)", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25, lw=0.5)
            if c == 0:
                ax.set_ylabel("mean share of\nwindow energy", fontsize=8)
            if r == 0 and c == 1:
                ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES, "edge_energy.%s" % ext), dpi=150)
    plt.close(fig)
    print("saved", os.path.join(FIGURES, "edge_energy.png"))


def screen(datasets, seeds):
    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    env = db.efficiency.environment()
    print("python %s, torch %s, gpu %s" % (env.get("python"), env.get("torch"), env.get("gpu")))
    for ds in datasets:
        if not db.cache_exists(ds):
            raise RuntimeError("no rebuilt cache for %s under %s" % (ds, OUT))
        table = db.ResultsTable(os.path.join(C.results_dir(ds, "exp1_screening"), "screening.csv"))
        configs = [dict(ds=ds, filter_code=f, norm_code=n,
                        representation=C.SCREENING_REPRESENTATION,
                        model_name=C.SCREENING_MODEL, protocol="screening", seed=s)
                   for f in C.FILTERS for n in C.NORMALIZERS for s in seeds]
        t0 = time.perf_counter()
        db.sweep(configs, table, desc="Exp1 %s (ingest fix)" % ds)
        print("   %s finished in %.1f min" % (ds, (time.perf_counter() - t0) / 60), flush=True)
        db.runner.clear_stores()


SCORE = "val_primary"


def agg_pipelines(df):
    a = (df.groupby(["filter", "norm", "pipeline"])[SCORE]
         .agg(["mean", "std", "count"]).reset_index())
    a["shortlist_score"] = a["mean"] - a["std"].fillna(0.0)
    a["rank"] = a["mean"].rank(ascending=False, method="min").astype(int)
    return a


def compare(datasets):
    from scipy.stats import spearmanr

    os.makedirs(TABLES, exist_ok=True)
    summary, lines = [], []
    for ds in datasets:
        s0 = pd.read_csv(os.path.join(ORIG_RESULTS, ds, "exp1_screening", "screening.csv"))
        s1 = pd.read_csv(os.path.join(C.results_dir(ds, "exp1_screening"), "screening.csv"))
        for col in ("n_train", "n_val", "n_groups_train"):
            a = s0.groupby("seed")[col].first()
            b = s1.groupby("seed")[col].first()
            if not a.equals(b.reindex(a.index)):
                raise RuntimeError("%s: %s differs between runs: %s vs %s" % (ds, col, dict(a), dict(b)))
        a0, a1 = agg_pipelines(s0), agg_pipelines(s1)
        m = a0.merge(a1, on=["filter", "norm", "pipeline"], how="outer",
                     suffixes=("_submitted", "_rebuilt"))
        p = s0[["pipeline", "seed", SCORE]].merge(s1[["pipeline", "seed", SCORE]],
                                                  on=["pipeline", "seed"],
                                                  suffixes=("_s", "_r"))
        p["d"] = p[SCORE + "_r"] - p[SCORE + "_s"]
        pd_ = p.groupby("pipeline")["d"].agg(["mean", "min", "max", "count"]).add_prefix("diff_")
        m = m.merge(pd_.reset_index(), on="pipeline", how="left")
        raw0 = float(a0.loc[a0.pipeline == "F0|N0", "mean"].iloc[0])
        raw1 = float(a1.loc[a1.pipeline == "F0|N0", "mean"].iloc[0])
        m["vs_raw_submitted"] = m["mean_submitted"] - raw0
        m["vs_raw_rebuilt"] = m["mean_rebuilt"] - raw1
        m.insert(0, "dataset", ds)
        m = m.sort_values("rank_rebuilt")
        m.to_csv(os.path.join(TABLES, "screening_compare_%s.csv" % ds), index=False)

        both = m.dropna(subset=["mean_submitted", "mean_rebuilt"])
        rho = spearmanr(both["mean_submitted"], both["mean_rebuilt"]).correlation
        sl0 = list(a0.sort_values("shortlist_score", ascending=False).pipeline.head(3))
        sl1 = list(a1.sort_values("shortlist_score", ascending=False).pipeline.head(3))
        fm0 = a0.groupby("filter")["mean"].mean()
        fm1 = a1.groupby("filter")["mean"].mean()
        nm0 = a0.groupby("norm")["mean"].mean()
        nm1 = a1.groupby("norm")["mean"].mean()
        seed_sd = float(s0.groupby("pipeline")[SCORE].std().median())
        summary.append(dict(
            dataset=ds, metric=C.primary_metric(ds),
            runs_submitted=len(s0), runs_rebuilt=len(s1),
            raw_F0N0_submitted=raw0, raw_F0N0_rebuilt=raw1,
            best_submitted=a0.sort_values("mean", ascending=False).pipeline.iloc[0],
            best_rebuilt=a1.sort_values("mean", ascending=False).pipeline.iloc[0],
            shortlist_submitted=" ".join(sl0), shortlist_rebuilt=" ".join(sl1),
            spearman_rank_30=rho, median_seed_sd_submitted=seed_sd,
            mean_abs_change=float(both.eval("mean_rebuilt - mean_submitted").abs().mean()),
            **{"filter_%s_submitted" % f: float(fm0.get(f, np.nan)) for f in C.FILTERS},
            **{"filter_%s_rebuilt" % f: float(fm1.get(f, np.nan)) for f in C.FILTERS},
            **{"norm_%s_submitted" % k: float(nm0.get(k, np.nan)) for k in C.NORMALIZERS},
            **{"norm_%s_rebuilt" % k: float(nm1.get(k, np.nan)) for k in C.NORMALIZERS},
        ))
        lines.append("== %s (%s, development validation score, mean of 3 seeds)"
                     % (ds, C.primary_metric(ds)))
        lines.append("raw F0|N0: submitted %.3f, rebuilt %.3f" % (raw0, raw1))
        lines.append("shortlist (mean - sd): submitted %s | rebuilt %s" % (sl0, sl1))
        lines.append("Spearman rank correlation over the pipelines: %.2f; median seed sd %.3f"
                     % (rho, seed_sd))
        lines.append("filter marginals (mean over normalizers), submitted -> rebuilt:")
        for f in C.FILTERS:
            lines.append("   %s %.3f -> %.3f" % (f, fm0.get(f, np.nan), fm1.get(f, np.nan)))
        lines.append("normalizer marginals, submitted -> rebuilt:")
        for k in C.NORMALIZERS:
            lines.append("   %s %.3f -> %.3f" % (k, nm0.get(k, np.nan), nm1.get(k, np.nan)))
        cols = ["pipeline", "mean_submitted", "rank_submitted", "mean_rebuilt", "rank_rebuilt",
                "diff_mean", "diff_min", "diff_max", "vs_raw_submitted", "vs_raw_rebuilt"]
        lines.append(m[cols].round(3).to_string(index=False))
        lines.append("")
    pd.DataFrame(summary).to_csv(os.path.join(TABLES, "screening_compare_summary.csv"), index=False)
    txt = "\n".join(lines)
    with open(os.path.join(TABLES, "screening_compare.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


def main():
    print("output root:", OUT, flush=True)
    for step in ARGS.steps:
        t0 = time.perf_counter()
        print("\n#### %s" % step, flush=True)
        if step == "rebuild":
            for ds in ARGS.datasets:
                rebuild(ds, ARGS.limit)
        elif step == "check":
            check(ARGS.datasets)
        elif step == "screen":
            screen(ARGS.datasets, ARGS.seeds)
        elif step == "compare":
            compare(ARGS.datasets)
        print("#### %s done in %.1f min" % (step, (time.perf_counter() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
