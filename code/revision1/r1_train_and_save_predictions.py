from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT = os.path.dirname(HERE)
if EXPERIMENT not in sys.path:
    sys.path.insert(0, EXPERIMENT)

import numpy as np
import pandas as pd

import das_bench as db

DATASET_ORDER = ["Xiamen", "Fin_Whale", "Brienz", "Brno", "DAS_10", "Utah_2024"]

RECOMMENDED = {
    "Utah_2024": ("F0|N3", "R1", "cnn1d"),
    "DAS_10": ("F0|N3", "R3", "cnn2d"),
    "Brno": ("F1|N2", "R2", "cnn2d"),
    "Xiamen": ("F0|N1", "R1", "cnn1d"),
    "Brienz": ("F0|N2", "R2", "cnn2d"),
    "Fin_Whale": ("F2|N3", "R2", "cnn2d"),
}

_RECOMMENDED_JSON = os.environ.get("R1_RECOMMENDED_JSON")
if _RECOMMENDED_JSON:
    with open(_RECOMMENDED_JSON, encoding="utf-8") as _f:
        RECOMMENDED.update({k: tuple(v) for k, v in json.load(_f).items()})

SPLIT_SEED = 0


def pred_name(pipeline: str, rep: str, model: str, seed: int) -> str:
    return "%s__%s__%s__seed%d.npz" % (pipeline.replace("|", "-"), rep, model, seed)


def build_jobs(datasets):
    with open(os.path.join(db.config.CROSS_DIR, "tables", "exp1_shortlist.json"),
              encoding="utf-8") as f:
        shortlist = json.load(f)
    jobs = []
    for ds in datasets:
        arms = ["F0|N0"] + [p for p in shortlist[ds] if p != "F0|N0"]
        configs = [(p, db.config.SCREENING_REPRESENTATION, db.config.SCREENING_MODEL,
                    "table6") for p in arms]
        rec = RECOMMENDED[ds]
        if (rec[0], rec[1], rec[2]) not in {(c[0], c[1], c[2]) for c in configs}:
            configs.append((rec[0], rec[1], rec[2], "recommended"))
        for seed in db.SEEDS:
            for (p, rep, model, role) in configs:
                jobs.append(dict(ds=ds, pipeline=p, rep=rep, model=model,
                                 role=role, seed=seed))
    return jobs


def fixed_split(store):
    split = db.splits.make_split(store, "group_aware", db.MAIN_RATIO, seed=SPLIT_SEED)
    man_path = os.path.join(db.config.PAPER_DIR, "split_manifests",
                            "%s_group_aware_%s_seed%d.csv"
                            % (store.ds, db.MAIN_RATIO, SPLIT_SEED))
    if os.path.exists(man_path):
        man = pd.read_csv(man_path)
        for part in ("train", "val", "test"):
            ref = np.sort(man.loc[man["partition"] == part, "window_id"].to_numpy())
            if not np.array_equal(np.sort(split[part]), ref):
                raise RuntimeError("Regenerated %s split of %s differs from the released "
                                   "manifest - refusing to continue" % (part, store.ds))
    else:
        print("  WARNING: no released manifest for %s; split not verified" % store.ds)
    return split


def rebuild_runs_csv(pred_root, runs_csv):
    rows = []
    for f in sorted(glob.glob(os.path.join(pred_root, "*", "*.npz"))):
        with np.load(f, allow_pickle=False) as d:
            rows.append(json.loads(str(d["meta"])))
    if rows:
        pd.DataFrame(rows).sort_values("finished").to_csv(runs_csv, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(db.config.RESULTS_ROOT, "_revision1"))
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="one dataset, one arm, one seed, one epoch")
    args = ap.parse_args()

    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    datasets = args.datasets or DATASET_ORDER
    jobs = build_jobs(datasets)
    if args.smoke:
        db.config.TRAIN["epochs"] = 1
        db.config.TRAIN["patience"] = 1
        jobs = [j for j in jobs if j["seed"] == 0][:1]

    pred_root = os.path.join(args.out, "predictions")
    os.makedirs(pred_root, exist_ok=True)
    runs_csv = os.path.join(args.out, "runs.csv")

    env = db.efficiency.environment()
    env["cudnn_deterministic"] = "True"
    env["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    env["train"] = {k: v for k, v in db.config.TRAIN.items()}
    env["split"] = "group_aware %s, split seed %d (released manifest)" % (db.MAIN_RATIO, SPLIT_SEED)
    with open(os.path.join(args.out, "environment_rerun.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)
    print("rerun on %s | torch %s | %d jobs -> %s"
          % (env.get("gpu", "cpu"), env.get("torch"), len(jobs), args.out), flush=True)

    splits, t_all = {}, time.perf_counter()
    for k, job in enumerate(jobs, 1):
        ds = job["ds"]
        ddir = os.path.join(pred_root, ds)
        os.makedirs(ddir, exist_ok=True)
        path = os.path.join(ddir, pred_name(job["pipeline"], job["rep"], job["model"],
                                            job["seed"]))
        tag = "[%2d/%d] %-9s %-5s %s %-5s seed %d (%s)" % (
            k, len(jobs), ds, job["pipeline"], job["rep"], job["model"], job["seed"],
            job["role"])
        if os.path.exists(path):
            print(tag, "done already - skipped", flush=True)
            continue

        store = db.get_store(ds)
        if ds not in splits:
            splits[ds] = fixed_split(store)
        split = splits[ds]
        f_code, n_code = job["pipeline"].split("|")
        t0 = time.perf_counter()
        row = db.run_one(ds, f_code, n_code, job["rep"], job["model"],
                         protocol="group_aware", ratio_key=db.MAIN_RATIO,
                         seed=job["seed"], store=store, split=split,
                         extra=dict(role=job["role"], rerun="revision1"),
                         keep_model=True)
        meta = {kk: vv for kk, vv in row.items() if not kk.startswith("_")}
        meta.update(wall_seconds=time.perf_counter() - t0, gpu=env.get("gpu", "cpu"),
                    finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        te = np.asarray(split["test"], dtype=np.int64)
        np.savez_compressed(
            path,
            proba_test=np.asarray(row["_proba_test"], dtype=np.float32),
            y_test=np.asarray(row["_y_test"], dtype=np.int64),
            test_idx=te,
            groups=store.groups[te].astype(str),
            classes=np.asarray(store.classes, dtype=str),
            meta=json.dumps(meta, default=str))
        rebuild_runs_csv(pred_root, runs_csv)
        print("%s  %s=%.4f  best_epoch=%s  %.0fs" % (
            tag, meta["primary_metric"], meta["test_primary"], meta["best_epoch"],
            meta["wall_seconds"]), flush=True)

        del row
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("all jobs finished in %.1f min" % ((time.perf_counter() - t_all) / 60), flush=True)


if __name__ == "__main__":
    main()
