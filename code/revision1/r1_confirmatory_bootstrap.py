from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT = os.path.dirname(HERE)
if EXPERIMENT not in sys.path:
    sys.path.insert(0, EXPERIMENT)

import numpy as np
import pandas as pd

import das_bench as db

B_MAIN = 10_000
BOOT_SEED = 20261127
MIN_GROUPS = 8
SEEDS = (0, 1, 2)
RAW = "F0|N0"
SCREEN = (db.config.SCREENING_REPRESENTATION, db.config.SCREENING_MODEL)
DATASETS = ["Utah_2024", "DAS_10", "Brno", "Xiamen", "Brienz", "Fin_Whale"]


def load_dataset(pred_root: str, ds: str):
    ref, arms = None, {}
    for f in sorted(glob.glob(os.path.join(pred_root, ds, "*.npz"))):
        d = np.load(f, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        key = (meta["pipeline"], meta["representation"], meta["model"])
        if ref is None:
            ref = dict(y=d["y_test"].astype(np.int64), idx=d["test_idx"],
                       groups=d["groups"].astype(str), classes=list(d["classes"]),
                       metric=meta["primary_metric"], role={})
        elif not (np.array_equal(ref["idx"], d["test_idx"])
                  and np.array_equal(ref["y"], d["y_test"])):
            raise RuntimeError("%s: %s was scored on a different test set" % (ds, f))
        arms.setdefault(key, {})[int(meta["seed"])] = d["proba_test"].astype(np.float64)
        ref["role"][key] = meta.get("role", "")
    return ref, arms


def group_index(groups, y):
    ug, ginv = np.unique(groups, return_inverse=True)
    comp = np.array(["|".join(map(str, sorted(set(y[ginv == g])))) for g in range(len(ug))])
    return ug, ginv, comp


def draw_counts(comp, B, rng, stratified=True):
    G = len(comp)
    rows = []
    if stratified:
        cols = []
        for s in np.unique(comp):
            members = np.where(comp == s)[0]
            cols.append(members[rng.integers(0, len(members), size=(B, len(members)))])
        picks = np.concatenate(cols, axis=1)
    else:
        picks = rng.integers(0, G, size=(B, G))
    flat = (np.arange(B)[:, None] * G + picks).ravel()
    return np.bincount(flat, minlength=B * G).reshape(B, G).astype(np.float64)


def group_confusion(y, pred, ginv, G, K):
    flat = (ginv * K + y) * K + pred
    return np.bincount(flat, minlength=G * K * K).reshape(G, K * K).astype(np.float64)


def macro_f1(conf, K, labels=None):
    c = conf.reshape(-1, K, K)
    tp = np.einsum("bii->bi", c)
    fp = c.sum(axis=1) - tp
    fn = c.sum(axis=2) - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    if labels is not None:
        return f1[:, labels].mean(axis=1)
    present = (c.sum(axis=1) > 0) | (c.sum(axis=2) > 0)
    return (f1 * present).sum(axis=1) / np.maximum(present.sum(axis=1), 1)


def average_precision(y, score, W):
    order = np.argsort(-score, kind="mergesort")
    s, yy = score[order], y[order].astype(np.float64)
    Ws = W[:, order]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp = np.cumsum(Ws * yy, axis=1)[:, last]
    fp = np.cumsum(Ws * (1.0 - yy), axis=1)[:, last]
    tot = tp[:, -1:]
    rec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
    prec = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
    rec_prev = np.concatenate([np.zeros((W.shape[0], 1)), rec[:, :-1]], axis=1)
    return ((rec - rec_prev) * prec).sum(axis=1)


class Scorer:
    def __init__(self, data):
        self.y = data["y"]
        self.metric = data["metric"]
        self.K = len(data["classes"])
        self.ug, self.ginv, self.comp = group_index(data["groups"], self.y)
        self.G = len(self.ug)
        self.labels = np.unique(self.y)

    def scores(self, proba, counts, mode="fixed"):
        if self.metric == "auprc":
            return average_precision(self.y, proba[:, 1], counts[:, self.ginv])
        conf = counts @ group_confusion(self.y, proba.argmax(1), self.ginv, self.G, self.K)
        return macro_f1(conf, self.K, self.labels if mode == "fixed" else None)

    def valid(self, counts, drop_single_class=False):
        cls_counts = counts @ np.stack([np.bincount(self.y[self.ginv == g],
                                                    minlength=self.K)
                                        for g in range(self.G)])
        present = cls_counts[:, self.labels] > 0
        all_present = present.all(axis=1)
        two_plus = present.sum(axis=1) >= 2
        return all_present, (two_plus if drop_single_class else np.ones_like(two_plus))


def p_value(d, B):
    lo = (1 + np.sum(d <= 0)) / (B + 1)
    hi = (1 + np.sum(d >= 0)) / (B + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(p):
    return db.stats.holm_correction(p)["p_adjusted"]


def analyse(ds, data, arms, B, stratified, mode, seeds, rng_seed, resample_seeds=True):
    sc = Scorer(data)
    keys = [(RAW,) + SCREEN] + sorted(k for k in arms
                                      if k[1:] == SCREEN and k[0] != RAW)
    missing = [(k, s) for k in keys for s in seeds if s not in arms.get(k, {})]
    if missing:
        raise RuntimeError("%s: missing predictions %s" % (ds, missing[:4]))

    rng = np.random.default_rng(rng_seed)
    counts = draw_counts(sc.comp, B, rng, stratified=stratified)
    all_present, keep = sc.valid(counts, drop_single_class=(mode == "union"))
    ones = np.ones((1, sc.G))
    n_keep, S = int(keep.sum()), len(seeds)
    if resample_seeds:
        draws = rng.integers(0, S, size=(n_keep, S))
        seed_w = np.stack([(draws == j).sum(axis=1) for j in range(S)], axis=1) / S
    else:
        seed_w = np.full((n_keep, S), 1.0 / S)

    per = {}
    for k in keys:
        pts = np.array([sc.scores(arms[k][s], ones, mode)[0] for s in seeds])
        boots = np.stack([sc.scores(arms[k][s], counts, mode) for s in seeds])[:, keep]
        per[k] = (pts, (seed_w * boots.T).sum(axis=1))

    n_groups = sc.G
    evaluable = n_groups >= MIN_GROUPS
    arm_rows, cmp_rows = [], []
    for k in keys:
        pts, boot = per[k]
        arm_rows.append(dict(
            dataset=ds, pipeline=k[0], representation=k[1], model=k[2],
            metric=data["metric"], **{"seed%d" % s: v for s, v in zip(seeds, pts)},
            mean=pts.mean(), sd_seeds=pts.std(ddof=1) if len(pts) > 1 else np.nan,
            lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
            n_test_groups=n_groups, n_test_windows=len(sc.y)))
    raw_pts, raw_boot = per[keys[0]]
    for k in keys[1:]:
        pts, boot = per[k]
        d = boot - raw_boot
        diff_seeds = pts - raw_pts
        cmp_rows.append(dict(
            dataset=ds, pipeline=k[0], vs=RAW, metric=data["metric"],
            diff=float(diff_seeds.mean()),
            **{"diff_seed%d" % s: v for s, v in zip(seeds, diff_seeds)},
            lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
            p_value=p_value(d, len(d)), n_boot=int(len(d)), B=B,
            resamples_missing_a_class=int((~all_present).sum()),
            n_test_groups=n_groups, evaluable=evaluable))
    if cmp_rows:
        adj = holm([r["p_value"] for r in cmp_rows])
        for r, a in zip(cmp_rows, adj):
            r["p_holm_within_dataset"] = float(a)
            r["significant"] = bool(evaluable and a < 0.05)
    return arm_rows, cmp_rows


def repro_seed0(ds, data, arms):
    from sklearn.metrics import average_precision_score, f1_score
    if data["metric"] == "auprc":
        sfn = lambda y, p: average_precision_score(y, p[:, 1])
    else:
        sfn = lambda y, p: f1_score(y, p.argmax(1), average="macro",
                                    zero_division=0)
    y, g = data["y"], data["groups"]
    p0 = arms[(RAW,) + SCREEN][0]
    rows = []
    for k in sorted(a for a in arms if a[1:] == SCREEN and a[0] != RAW):
        r = db.stats.paired_group_bootstrap(y, arms[k][0], p0, g, sfn, n_boot=1000)
        rows.append(dict(dataset=ds, pipeline=k[0], vs=RAW, **r))
    if rows:
        adj = holm([r["p_value"] for r in rows])
        for r, a in zip(rows, adj):
            r["p_holm_within_dataset"] = float(a)
    return rows


def self_check(data, arms, n=25):
    from sklearn.metrics import average_precision_score, f1_score
    sc = Scorer(data)
    rng = np.random.default_rng(1)
    counts = draw_counts(sc.comp, n, rng, stratified=True)
    k = next(iter(arms))
    proba = arms[k][min(arms[k])]
    mine = sc.scores(proba, counts, "fixed")
    worst = 0.0
    for b in range(n):
        idx = np.concatenate([np.repeat(np.where(sc.ginv == g)[0], int(c))
                              for g, c in enumerate(counts[b]) if c > 0])
        if sc.metric == "auprc":
            ref = average_precision_score(sc.y[idx], proba[idx, 1])
        else:
            ref = f1_score(sc.y[idx], proba[idx].argmax(1), labels=sc.labels,
                           average="macro", zero_division=0)
        worst = max(worst, abs(ref - mine[b]))
    return worst


def brienz_grouped_cv():
    path = os.path.join(db.config.RESULTS_ROOT, "Brienz", "exp2_splits", "grouped_cv.csv")
    g = pd.read_csv(path)
    piv = g.pivot_table(index="fold", columns="pipeline", values="test_primary")
    rows = []
    for p in [c for c in piv.columns if c != RAW]:
        d = piv[p] - piv[RAW]
        rows.append(dict(dataset="Brienz", pipeline=p, vs=RAW, n_folds=int(d.notna().sum()),
                         score_mean=float(piv[p].mean()), score_sd=float(piv[p].std(ddof=1)),
                         raw_mean=float(piv[RAW].mean()),
                         diff_mean=float(d.mean()), diff_sd=float(d.std(ddof=1)),
                         diff_min=float(d.min()), diff_max=float(d.max()),
                         folds_positive=int((d > 0).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(db.config.RESULTS_ROOT, "_revision1"))
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--B", type=int, default=B_MAIN)
    ap.add_argument("--submitted-root", default=db.config.RESULTS_ROOT,
                    help="results root holding the submitted Table 6 (_audit/tables); "
                         "the original Results folder when running on a rerun copy")
    args = ap.parse_args()

    pred_root = os.path.join(args.root, "predictions")
    out = os.path.join(args.root, "tables")
    os.makedirs(out, exist_ok=True)

    arm_main, cmp_main, cmp_avg, cmp_unstrat, rep_rows, cov_rows = [], [], [], [], [], []
    for ds in args.datasets:
        i = DATASETS.index(ds)
        data, arms = load_dataset(pred_root, ds)
        if data is None:
            print("%-9s no predictions yet" % ds)
            continue
        try:
            a, c = analyse(ds, data, arms, args.B, True, "fixed", SEEDS, BOOT_SEED + i)
        except RuntimeError as exc:
            print("%-9s skipped: %s" % (ds, exc))
            continue
        err = self_check(data, arms)
        print("%-9s self-check vs scikit-learn: max |diff| = %.2e" % (ds, err))
        if err > 1e-9:
            raise RuntimeError("vectorised metric disagrees with scikit-learn on %s" % ds)
        arm_main += a
        cmp_main += c
        _, ca = analyse(ds, data, arms, args.B, True, "fixed", SEEDS, BOOT_SEED + i,
                        resample_seeds=False)
        cmp_avg += ca
        _, cu = analyse(ds, data, arms, args.B, False, "union", SEEDS, BOOT_SEED + i)
        cmp_unstrat += cu
        rep_rows += repro_seed0(ds, data, arms)

        sc = Scorer(data)
        cnt = draw_counts(sc.comp, args.B, np.random.default_rng(BOOT_SEED), stratified=False)
        allp, _ = sc.valid(cnt)
        cov_rows.append(dict(dataset=ds, n_test_groups=sc.G,
                             n_test_classes=len(sc.labels), n_classes=sc.K,
                             strata={s: int((sc.comp == s).sum()) for s in np.unique(sc.comp)},
                             unstratified_resamples_missing_a_class=float((~allp).mean())))

    if not cmp_main:
        print("nothing to analyse yet")
        return
    pd.DataFrame(arm_main).to_csv(os.path.join(out, "arm_scores_3seed.csv"), index=False)
    pd.DataFrame(cmp_main).to_csv(os.path.join(out, "table6_confirmatory_3seed.csv"), index=False)
    pd.DataFrame(cmp_avg).to_csv(os.path.join(out, "sensitivity_seed_averaged.csv"), index=False)
    pd.DataFrame(cmp_unstrat).to_csv(os.path.join(out, "sensitivity_unstratified.csv"),
                                     index=False)
    pd.DataFrame(rep_rows).to_csv(os.path.join(out, "repro_seed0_original_procedure.csv"),
                                  index=False)
    pd.DataFrame(cov_rows).to_csv(os.path.join(out, "resample_class_coverage.csv"), index=False)
    if "Brienz" in args.datasets:
        brienz_grouped_cv().to_csv(os.path.join(out, "brienz_grouped_cv_paired.csv"), index=False)

    sub = pd.read_csv(os.path.join(args.submitted_root, "_audit", "tables",
                                   "confirmatory_pairwise_guarded.csv"))
    new = pd.DataFrame(cmp_main)
    rep = pd.DataFrame(rep_rows)
    m = (sub[["dataset", "pipeline", "diff", "lo", "hi", "p_holm_within_dataset"]]
         .rename(columns=lambda c: c if c in ("dataset", "pipeline") else "submitted_" + c)
         .merge(rep[["dataset", "pipeline", "diff", "lo", "hi", "p_holm_within_dataset"]]
                .rename(columns=lambda c: c if c in ("dataset", "pipeline") else "repro_seed0_" + c),
                on=["dataset", "pipeline"], how="right")
         .merge(new[["dataset", "pipeline", "diff", "lo", "hi", "p_holm_within_dataset",
                     "significant", "evaluable"]]
                .rename(columns=lambda c: c if c in ("dataset", "pipeline") else "new_" + c),
                on=["dataset", "pipeline"], how="left"))
    for tag, rows in (("seedavg", cmp_avg), ("unstrat", cmp_unstrat)):
        s = pd.DataFrame(rows)[["dataset", "pipeline", "lo", "hi", "p_holm_within_dataset",
                                "significant"]]
        m = m.merge(s.rename(columns=lambda c: c if c in ("dataset", "pipeline")
                             else "%s_%s" % (tag, c)), on=["dataset", "pipeline"], how="left")
    m.to_csv(os.path.join(out, "table6_submitted_vs_new.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(m.round(3).to_string(index=False))
    print("\nsignificant (new, evaluable only): %d of %d"
          % (int(new["significant"].sum()), len(new)))


if __name__ == "__main__":
    main()
