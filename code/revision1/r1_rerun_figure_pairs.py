from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

FIGURES = [
    ("Fig01", "_paper/figures/fig02_dataset_overview.png"),
    ("Fig02", "_paper/figures/fig03_representative_signals.png"),
    ("Fig03", "_paper/figures/fig04_frequency_characteristics.png"),
    ("Fig04", "_paper/figures/fig_exp0_class_distribution_raw.png"),
    ("Fig05", "_paper/figures/fig01_workflow.png"),
    ("Fig06", "_paper/figures/fig05_filter_normalization_heatmap.png"),
    ("Fig07", "_paper/figures/fig12_preservation_vs_performance.png"),
    ("Fig08", "_cross_dataset/figures/exp1_marginal_effects.png"),
    ("Fig09", "_paper/figures/fig07_random_vs_group_gap.png"),
    ("Fig10", "_paper/figures/fig08_protocol_degradation.png"),
    ("Fig11", "_paper/figures/fig06_performance_vs_split_ratio.png"),
    ("Fig12", "_paper/figures/fig09_representation_interaction.png"),
    ("Fig13", "_paper/figures/fig10_model_preprocessing_interaction.png"),
    ("Fig15", "_paper/figures/fig11_robustness_curves.png"),
    ("Fig16", "_cross_dataset/figures/exp5_accuracy_vs_robustness.png"),
    ("Fig17", "_paper/figures/fig13_cross_dataset_rank_heatmap.png"),
    ("Fig18", "_paper/figures/fig14_transfer_regret.png"),
    ("Fig19", "_paper/figures/fig15_zeroshot_fewshot.png"),
    ("Fig20", "_paper/figures/fig_ablation_components.png"),
    ("Fig21", "_paper/figures/fig16_performance_vs_cost.png"),
    ("Fig22", "_revision1/figures/error_confusion_matrices.png"),
    ("Fig23", "_revision1/figures/error_examples.png"),
    ("Fig24", "_paper/figures/fig17_decision_framework.png"),
]
WIDTH = 2400
BAND = 70


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def labelled(img, text):
    img = img.convert("RGB")
    h = int(round(img.height * WIDTH / img.width))
    img = img.resize((WIDTH, h), Image.LANCZOS)
    out = Image.new("RGB", (WIDTH, h + BAND), "white")
    ImageDraw.Draw(out).text((20, 12), text, fill=(0, 0, 0), font=font(42))
    out.paste(img, (0, BAND))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submitted", default=os.path.join("..", "Results"))
    ap.add_argument("--rerun", default=os.path.join("..", "Results_rev1"))
    ap.add_argument("--out", default=os.path.join("..", "Results_rev1", "_rerun", "compare", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for fig, rel in FIGURES:
        a = os.path.join(args.submitted, *rel.split("/"))
        b = os.path.join(args.rerun, *rel.split("/"))
        row = dict(figure=fig, file=rel, submitted=os.path.exists(a), rerun=os.path.exists(b))
        if row["submitted"] and row["rerun"]:
            ia, ib = Image.open(a), Image.open(b)
            same = ia.size == ib.size and np.array_equal(np.asarray(ia), np.asarray(ib))
            row["identical"] = bool(same)
            row["rerun_modified"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(b)))
            if not same:
                top = labelled(ia, "%s  SUBMITTED  (%s)" % (fig, rel))
                bot = labelled(ib, "%s  RERUN  (%s)" % (fig, rel))
                both = Image.new("RGB", (WIDTH, top.height + bot.height + 20), (200, 200, 200))
                both.paste(top, (0, 0))
                both.paste(bot, (0, top.height + 20))
                name = "%s_%s" % (fig, os.path.basename(rel))
                both.save(os.path.join(args.out, name))
                row["pair"] = name
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.out, "figure_pairs.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
