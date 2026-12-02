from __future__ import annotations

import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT = os.path.dirname(HERE)
if EXPERIMENT not in sys.path:
    sys.path.insert(0, EXPERIMENT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import das_bench as db
from das_bench.preprocess import apply_filter
from r1_train_and_save_predictions import RECOMMENDED, fixed_split, pred_name

SEEDS = (0, 1, 2)
DATASETS = ["Utah_2024", "DAS_10", "Brno", "Xiamen", "Brienz", "Fin_Whale"]
TITLES = {"Utah_2024": "Utah FORGE", "DAS_10": "DAS-10", "Brno": "Brno",
          "Xiamen": "Xiamen", "Brienz": "Brienz", "Fin_Whale": "Fin whale"}


def load(pred_root, ds):
    f, rep, model = RECOMMENDED[ds]
    P, ref = [], None
    for s in SEEDS:
        d = np.load(os.path.join(pred_root, ds, pred_name(f, rep, model, s)))
        if ref is None:
            ref = dict(y=d["y_test"].astype(int), idx=d["test_idx"],
                       groups=d["groups"].astype(str), classes=[str(c) for c in d["classes"]])
        P.append(d["proba_test"].astype(np.float64))
    ref.update(P=np.stack(P), pipeline=f, rep=rep, model=model,
               metric=db.primary_metric(ds))
    return ref


def score(y, p, metric, labels):
    from sklearn.metrics import average_precision_score, f1_score
    if metric == "auprc":
        return float(average_precision_score(y, p[:, 1]))
    return float(f1_score(y, p.argmax(1), labels=labels, average="macro", zero_division=0))


def raw_rms(store, idx, chunk=64, edge=0.01):
    out = np.empty(len(idx))
    for s in range(0, len(idx), chunk):
        x = store.load(idx[s:s + chunk]).astype(np.float64)
        m = max(1, int(round(edge * x.shape[-1])))
        x = x[..., m:x.shape[-1] - m]
        x = x - x.mean(axis=-1, keepdims=True)
        out[s:s + chunk] = np.sqrt(np.mean(x ** 2, axis=(1, 2)))
    return out


def analyse(ds, d, store):
    y, P, K = d["y"], d["P"], len(d["classes"])
    labels = np.unique(y)
    pred = P.argmax(axis=2)
    wrong = pred != y[None, :]
    conf_pred = np.take_along_axis(P, pred[..., None], axis=2)[..., 0]
    n_wrong = wrong.sum(axis=0)

    cm = np.zeros((K, K), dtype=np.int64)
    for s in range(len(SEEDS)):
        np.add.at(cm, (y, pred[s]), 1)

    rows = []
    for k in range(K):
        rec, pre, f1 = [], [], []
        for s in range(len(SEEDS)):
            tp = np.sum((pred[s] == k) & (y == k))
            fp = np.sum((pred[s] == k) & (y != k))
            fn = np.sum((pred[s] != k) & (y == k))
            rec.append(tp / (tp + fn) if tp + fn else np.nan)
            pre.append(tp / (tp + fp) if tp + fp else np.nan)
            f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan)
        off = cm[k].copy()
        off[k] = 0
        rows.append(dict(dataset=ds, cls=d["classes"][k], support_windows=int((y == k).sum()),
                         support_groups=int(len(np.unique(d["groups"][y == k]))),
                         recall_mean=np.nanmean(rec), recall_sd=np.nanstd(rec, ddof=1),
                         precision_mean=np.nanmean(pre), precision_sd=np.nanstd(pre, ddof=1),
                         f1_mean=np.nanmean(f1), f1_sd=np.nanstd(f1, ddof=1),
                         most_common_wrong_prediction=(d["classes"][int(off.argmax())]
                                                       if off.sum() else "")))
    per_class = pd.DataFrame(rows)

    conf_rows = []
    for a in range(K):
        for b in range(K):
            if a != b and cm[a, b] > 0:
                conf_rows.append(dict(dataset=ds, true=d["classes"][a], predicted=d["classes"][b],
                                      count_pooled=int(cm[a, b]),
                                      share_of_errors=cm[a, b] / max(wrong.sum(), 1),
                                      share_of_true_class=cm[a, b] / max(cm[a].sum(), 1)))
    confusions = (pd.DataFrame(conf_rows).sort_values("count_pooled", ascending=False)
                  if conf_rows else pd.DataFrame())

    ug, ginv = np.unique(d["groups"], return_inverse=True)
    err_per_group = np.bincount(ginv, weights=wrong.sum(axis=0), minlength=len(ug))
    total_err = err_per_group.sum()
    top = max(1, int(np.ceil(0.10 * len(ug))))
    share_top10 = np.sort(err_per_group)[::-1][:top].sum() / total_err if total_err else np.nan

    rms = raw_rms(store, d["idx"])
    terc = np.quantile(np.log10(rms + 1e-30), [1 / 3, 2 / 3])
    t_id = np.digitize(np.log10(rms + 1e-30), terc)
    err_rate = wrong.mean(axis=0)
    by_t = [float(err_rate[t_id == t].mean()) for t in range(3)]

    scores = [score(y, P[s], d["metric"], labels) for s in range(len(SEEDS))]
    any_wrong = n_wrong > 0
    summary = dict(
        dataset=ds, pipeline=d["pipeline"], representation=d["rep"], model=d["model"],
        metric=d["metric"], score_mean=np.mean(scores), score_sd=np.std(scores, ddof=1),
        n_test_windows=len(y), n_test_groups=len(ug),
        error_rate_mean=float(wrong.mean()),
        windows_wrong_any_seed=int(any_wrong.sum()),
        windows_wrong_all_seeds=int((n_wrong == len(SEEDS)).sum()),
        systematic_share=float((n_wrong == len(SEEDS)).sum() / max(any_wrong.sum(), 1)),
        groups_with_errors=int((err_per_group > 0).sum()),
        share_errors_in_worst_10pct_groups=float(share_top10),
        confident_error_share=float((conf_pred[wrong] >= 0.9).mean()) if wrong.any() else np.nan,
        mean_confidence_errors=float(conf_pred[wrong].mean()) if wrong.any() else np.nan,
        mean_confidence_correct=float(conf_pred[~wrong].mean()),
        error_rate_low_rms=by_t[0], error_rate_mid_rms=by_t[1], error_rate_high_rms=by_t[2],
        top_confusion=("%s -> %s" % (confusions.iloc[0]["true"], confusions.iloc[0]["predicted"])
                       if len(confusions) else ""),
        top_confusion_share=(float(confusions.iloc[0]["share_of_errors"])
                             if len(confusions) else np.nan))
    extra = dict(cm=cm, pred=pred, wrong=wrong, n_wrong=n_wrong, rms=rms)
    return summary, per_class, confusions, extra


def pick_examples(ds, d, ex, confusions):
    y, P = d["y"], d["P"]
    meanP = P.mean(axis=0)
    if not len(confusions):
        return None
    a = d["classes"].index(confusions.iloc[0]["true"])
    b = d["classes"].index(confusions.iloc[0]["predicted"])
    err = np.where((y == a) & (ex["pred"] == b).any(axis=0))[0]
    k_err = err[np.lexsort((-meanP[err, b], -(ex["pred"][:, err] == b).sum(axis=0)))[0]]
    n_correct = len(SEEDS) - ex["n_wrong"]

    def reference(c):
        cand = np.where((y == c) & (n_correct > 0))[0]
        if not len(cand):
            return None, 0
        k = cand[np.lexsort((-meanP[cand, c], -n_correct[cand]))[0]]
        return int(k), int(n_correct[k])

    k_a, s_a = reference(a)
    k_b, s_b = reference(b)
    return dict(a=a, b=b, err=int(k_err), ok_a=k_a, ok_b=k_b, seeds_a=s_a, seeds_b=s_b,
                p_err=float(meanP[k_err, b]), seeds_err=int((ex["pred"][:, k_err] == b).sum()),
                p_a=float(meanP[k_a, a]) if k_a is not None else np.nan,
                p_b=float(meanP[k_b, b]) if k_b is not None else np.nan)


def preprocessed(ds, d, store, split, rows):
    f, n = d["pipeline"].split("|")
    pipe = db.Pipeline(ds, f, n, d["rep"])
    pipe.fit(store, split["train"])
    raw = store.load(d["idx"][rows])
    return pipe.norm.transform(apply_filter(raw, f, pipe.cfg, store.fs))


DISPLAY = {
    "Background_Noise": "background", "Cable_Deployment": "cable deploy.",
    "Drilling": "drilling", "Rolling": "rolling", "Tapping": "tapping",
    "Train_Passing": "train passing", "door_wood_knock": "door knock",
    "glass_breaking": "glass break", "hand_saw": "hand saw", "openclose": "open/close",
    "manipulation": "manipulation", "fin_whale_call": "call",
    "class0": "vehicle noise", "class1": "random noise", "class3": "narrow-band noise",
}
SPECTRAL_MAX_CHANNELS = 16


def short(name, n=None):
    return DISPLAY.get(name, name.replace("_", " "))


def figure_confusions(results, out_dir):
    import matplotlib.pyplot as plt
    db.viz.setup()
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4))
    for ax, (ds, r) in zip(axes.ravel(), results.items()):
        cm = r["extra"]["cm"].astype(float)
        present = np.where(cm.sum(axis=1) > 0)[0]
        m = cm[present][:, present]
        m = m / np.clip(m.sum(axis=1, keepdims=True), 1, None)
        names = [short(r["data"]["classes"][i]) for i in present]
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=60, ha="right", fontsize=5.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=5.5)
        ax.grid(False)
        small = len(names) <= 6
        for i in range(len(names)):
            for j in range(len(names)):
                if small or m[i, j] >= 0.10:
                    ax.text(j, i, ("%.2f" if small else "%.1f") % m[i, j], ha="center",
                            va="center", fontsize=5.5 if small else 4.5,
                            color="white" if m[i, j] > 0.5 else "black")
        s = r["summary"]
        ax.set_title("%s  (%s, %s)\n%s %.3f $\\pm$ %.3f" % (
            TITLES[ds], r["data"]["pipeline"], r["data"]["rep"],
            "AUPRC" if s["metric"] == "auprc" else "macro-F1", s["score_mean"], s["score_sd"]),
            fontsize=7)
    for ax in axes.ravel()[len(results):]:
        ax.axis("off")
    for ax in axes[1]:
        ax.set_xlabel("Predicted", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("True", fontsize=7)
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, "error_confusion_matrices.%s" % ext)
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


def figure_examples(results, stores, splits, out_dir):
    import matplotlib.pyplot as plt
    db.viz.setup()
    sel = [(ds, r) for ds, r in results.items() if r["example"] is not None]
    fig, axes = plt.subplots(len(sel), 3, figsize=(7.2, 1.3 * len(sel)), squeeze=False)
    for row, (ds, r) in enumerate(sel):
        d, e = r["data"], r["example"]
        store = stores[ds]
        keys = [e["err"], e["ok_a"], e["ok_b"]]
        avail = [k for k in keys if k is not None]
        X = preprocessed(ds, d, store, splits[ds], np.asarray(avail))
        lookup = dict(zip(avail, X))
        m = X.shape[-1] // 10
        v = np.percentile(np.abs(X[..., m:X.shape[-1] - m]), 99) or 1.0
        fs = store.fs
        cls = d["classes"]
        spectral = X.shape[1] <= SPECTRAL_MAX_CHANNELS
        if spectral:
            from scipy.signal import spectrogram
            from das_bench.represent import _stft_params
            nper, nover = _stft_params(X.shape[-1])
            spec = {}
            for k2, x2 in lookup.items():
                fr, tt, S = spectrogram(x2.mean(axis=0), fs=fs, nperseg=nper, noverlap=nover)
                spec[k2] = (fr, tt, 10 * np.log10(S + 1e-12))
            allv = np.concatenate([s[2].ravel() for s in spec.values()])
            lo_db, hi_db = np.percentile(allv, [5, 99.5])
        def ref_title(c, p, s):
            if s == len(SEEDS):
                return "Correct %s (p=%.2f)" % (short(cls[c]), p)
            return "%s, correct in %d/3 seeds (p=%.2f)" % (short(cls[c]), s, p)

        titles = ["Error: %s $\\rightarrow$ %s (p=%.2f, %d/3 seeds)"
                  % (short(cls[e["a"]]), short(cls[e["b"]]), e["p_err"], e["seeds_err"]),
                  ref_title(e["a"], e["p_a"], e["seeds_a"]),
                  ref_title(e["b"], e["p_b"], e["seeds_b"])]
        for col, k in enumerate(keys):
            ax = axes[row, col]
            ax.grid(False)
            if k is None:
                ax.text(0.5, 0.5, "no %s window was\nclassified correctly by any seed"
                        % short(cls[e["a"] if col == 1 else e["b"]]),
                        ha="center", va="center", transform=ax.transAxes, fontsize=6)
                ax.axis("off")
                continue
            x = lookup[k]
            T = x.shape[-1] / fs
            if spectral:
                fr, tt, S = spec[k]
                ax.imshow(S, aspect="auto", origin="lower", cmap=db.viz.SEQUENTIAL,
                          vmin=lo_db, vmax=hi_db, extent=[0, T, fr[0] / 1e3, fr[-1] / 1e3],
                          interpolation="nearest")
                if col == 0:
                    ax.set_ylabel("frequency (kHz)", fontsize=6)
            else:
                dx = store.cfg.dx_m
                span = x.shape[0] * (dx * store.cfg.ch_step if dx else 1.0)
                ax.imshow(x, aspect="auto", cmap=db.viz.DIVERGING, vmin=-v, vmax=v,
                          extent=[0, T, span, 0], interpolation="nearest")
                if col == 0:
                    ax.set_ylabel("distance (m)" if dx else "channel", fontsize=6)
            ax.set_title(titles[col], fontsize=6.2)
            ax.tick_params(labelsize=5.5)
            if row == len(sel) - 1:
                ax.set_xlabel("time (s)", fontsize=6)
        axes[row, 0].annotate(TITLES[ds], xy=(-0.42, 0.5), xycoords="axes fraction",
                              rotation=90, va="center", ha="center", fontsize=7.5,
                              fontweight="bold")
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, "error_examples.%s" % ext)
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(db.config.RESULTS_ROOT, "_revision1"))
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    args = ap.parse_args()
    pred_root = os.path.join(args.root, "predictions")
    tdir = os.path.join(args.root, "tables")
    fdir = os.path.join(args.root, "figures")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)

    results, stores, splits = {}, {}, {}
    summ, pcl, cnf = [], [], []
    for ds in args.datasets:
        try:
            d = load(pred_root, ds)
        except FileNotFoundError as exc:
            print("%-9s missing predictions (%s) - skipped" % (ds, exc))
            continue
        store = db.get_store(ds)
        stores[ds], splits[ds] = store, fixed_split(store)
        if not np.array_equal(np.asarray(d["idx"]), np.asarray(splits[ds]["test"])):
            raise RuntimeError("%s: saved predictions are not on the fixed test split" % ds)
        s, pc, cf, ex = analyse(ds, d, store)
        example = pick_examples(ds, d, ex, cf)
        if example:
            s.update(example_window=int(d["idx"][example["err"]]),
                     example_group=str(d["groups"][example["err"]]))
        results[ds] = dict(data=d, summary=s, extra=ex, example=example)
        summ.append(s)
        pcl.append(pc)
        if len(cf):
            cnf.append(cf)
        print("%-9s %s=%.3f+/-%.3f  error rate %.3f  systematic %.0f%%  worst-10%%-groups %.0f%%  "
              "top: %s (%.0f%%)" % (ds, s["metric"], s["score_mean"], s["score_sd"],
                                    s["error_rate_mean"], 100 * s["systematic_share"],
                                    100 * s["share_errors_in_worst_10pct_groups"]
                                    if np.isfinite(s["share_errors_in_worst_10pct_groups"]) else 0,
                                    s["top_confusion"], 100 * (s["top_confusion_share"] or 0)))

    if not results:
        return
    pd.DataFrame(summ).to_csv(os.path.join(tdir, "error_summary.csv"), index=False)
    pd.concat(pcl).to_csv(os.path.join(tdir, "error_per_class.csv"), index=False)
    if cnf:
        pd.concat(cnf).to_csv(os.path.join(tdir, "error_confusions.csv"), index=False)
    print("figures:", figure_confusions(results, fdir)[0],
          figure_examples(results, stores, splits, fdir)[0])


if __name__ == "__main__":
    main()
