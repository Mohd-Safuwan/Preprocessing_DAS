from __future__ import annotations

import argparse
import filecmp
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
SUBMITTED = os.path.join(PROJECT, "Results")
STAGED = {"Brno": os.path.join(SUBMITTED, "_revision1", "ingest_fix", "Brno"),
          "Fin_Whale": os.path.join(SUBMITTED, "_revision1", "ingest_fix_margin", "Fin_Whale")}
DS = ["Utah_2024", "DAS_10", "Brno", "Xiamen", "Brienz", "Fin_Whale"]
CLEAN = ["Utah_2024", "DAS_10", "Xiamen", "Brienz"]
EXPECTED = dict(stable="F2|N3", recommended="F2|N3",
                transfer={t: "F2|N3" for t in DS})


def screening(base, ds):
    return pd.read_csv(os.path.join(base, ds, "exp1_screening", "screening.csv"))


def ranks(frames):
    e = pd.concat(frames, ignore_index=True)
    agg = e.groupby(["dataset", "pipeline"], as_index=False)["val_primary"].mean()
    agg["rank"] = agg.groupby("dataset")["val_primary"].rank(ascending=False)
    return agg


def rule(agg):
    return (agg.groupby("pipeline").agg(median_rank=("rank", "median"), var_rank=("rank", "var"))
            .fillna({"var_rank": 0.0}).sort_values(["median_rank", "var_rank"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    root = os.path.abspath(ap.parse_args().root)
    lines, ok = [], True

    def say(s=""):
        lines.append(s)
        print(s, flush=True)

    say("Phase 2 checkpoint, results root %s" % root)
    say("\n1. Tables")
    for ds in CLEAN:
        same = filecmp.cmp(os.path.join(root, ds, "exp1_screening", "screening.csv"),
                           os.path.join(SUBMITTED, ds, "exp1_screening", "screening.csv"),
                           shallow=False)
        say("   %-10s screening table identical to the submitted one: %s" % (ds, same))
        ok &= same
    for ds in ("Brno", "Fin_Whale"):
        d = screening(root, ds)
        grid = d.groupby("pipeline")["seed"].nunique()
        full = len(grid) == 30 and bool((grid == 3).all()) and len(d) == 90
        say("   %-10s %d rows, %d pipelines x seeds complete: %s"
            % (ds, len(d), len(grid), full))
        ok &= full

    agg = ranks([screening(root, ds) for ds in DS])
    say("\n2. Cross-dataset choices (notebook rules) on the rerun screening")
    st = agg.groupby("pipeline")["rank"].median().sort_values()
    r = rule(agg)
    say("   Exp 4 stable pipeline: %s (median rank %.1f); next %s"
        % (st.index[0], st.iloc[0], ", ".join("%s %.1f" % kv for kv in st.iloc[1:4].items())))
    say("   Exp 9 recommended:     %s (median rank %.1f, variance %.1f)"
        % (r.index[0], r["median_rank"].iloc[0], r["var_rank"].iloc[0]))
    ok &= st.index[0] == EXPECTED["stable"] and r.index[0] == EXPECTED["recommended"]
    for t in DS:
        rt = rule(agg[agg["dataset"] != t])
        hit = rt.index[0] == EXPECTED["transfer"][t]
        say("   Exp 8.1 transfer to %-10s %s (median rank %.1f on the other five)%s"
            % (t, rt.index[0], rt["median_rank"].iloc[0], "" if hit else "  <-- differs from plan"))
        ok &= hit

    say("\n3. Brno and fin whale: submitted, staged check, rerun")
    with open(os.path.join(root, "_cross_dataset", "tables", "exp1_shortlist.json"),
              encoding="utf-8") as f:
        shortlist = json.load(f)
    for ds in ("Brno", "Fin_Whale"):
        for label, frame in (("submitted", screening(SUBMITTED, ds)),
                             ("staged", pd.read_csv(os.path.join(STAGED[ds], "exp1_screening",
                                                                 "screening.csv"))),
                             ("rerun", screening(root, ds))):
            m = frame.groupby("pipeline")["val_primary"].mean().sort_values(ascending=False)
            say("   %-10s %-9s raw %.3f | best %s %.3f | top 5: %s"
                % (ds, label, m.get("F0|N0", float("nan")), m.index[0], m.iloc[0],
                   ", ".join("%s %.3f" % kv for kv in m.iloc[:5].items())))
        say("   %-10s rerun shortlist (notebook 03): %s" % (ds, shortlist.get(ds)))

    say("\nCHECKPOINT %s" % ("PASSED: the rest of the plan applies unchanged" if ok else
                            "FAILED: stop and report before Phase 3"))
    os.makedirs(os.path.join(root, "_rerun"), exist_ok=True)
    with open(os.path.join(root, "_rerun", "checkpoint_phase2.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
