from __future__ import annotations

import argparse
import glob
import os
import shutil

import pandas as pd

DATASETS = ["Brno", "Fin_Whale"]
EXPERIMENT_DIRS = ["exp1_screening", "exp2_splits", "exp3_representation", "exp4_models",
                   "exp5_robustness", "exp6_preservation", "exp8_transfer", "exp9_ablation"]
REGENERATED = [("_cross_dataset", "tables", "exp8_zeroshot.csv"),
               ("_cross_dataset", "tables", "exp8_fewshot.csv"),
               ("_paper", "tables", "table14_preprocessing_transfer.csv"),
               ("_paper", "tables", "table15_zeroshot_fewshot.csv"),
               ("_audit", "tables", "zeroshot_source_vs_target.csv")]


def n_rows(path):
    try:
        return len(pd.read_csv(path))
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    root = os.path.abspath(ap.parse_args().root)
    if os.path.basename(root) != "Results_rev1" or not os.path.isdir(root):
        raise SystemExit("refusing: %s is not a Results_rev1 folder" % root)
    log = []

    def gone(path, what, rows=""):
        log.append(dict(action=what, path=os.path.relpath(path, root), rows=rows))

    for ds in DATASETS:
        for sub in EXPERIMENT_DIRS:
            for f in sorted(glob.glob(os.path.join(root, ds, sub, "*"))):
                if os.path.isfile(f):
                    gone(f, "deleted file", n_rows(f))
                    os.remove(f)

    p = os.path.join(root, "Brienz", "exp8_transfer", "preprocessing_transfer.csv")
    t = pd.read_csv(p)
    drop = t["pipeline"] == "F0|N3"
    t[~drop].to_csv(p, index=False)
    gone(p, "deleted rows pipeline F0|N3", int(drop.sum()))

    for parts in REGENERATED:
        f = os.path.join(root, *parts)
        if os.path.exists(f):
            gone(f, "deleted file", n_rows(f))
            os.remove(f)

    for ds in DATASETS:
        d = os.path.join(root, "_revision1", "predictions", ds)
        if os.path.isdir(d):
            gone(d, "deleted folder (prediction files)", len(os.listdir(d)))
            shutil.rmtree(d)
    p = os.path.join(root, "_revision1", "runs.csv")
    if os.path.exists(p):
        r = pd.read_csv(p)
        drop = r["dataset"].isin(DATASETS)
        r[~drop].to_csv(p, index=False)
        gone(p, "deleted rows dataset Brno/Fin_Whale", int(drop.sum()))

    out = os.path.join(root, "_rerun")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(log)
    df.to_csv(os.path.join(out, "purge_log.csv"), index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
