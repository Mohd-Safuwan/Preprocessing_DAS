from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
           "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
DIVERGING = "RdBu_r"
SEQUENTIAL = "viridis"


def setup(style: str = "paper") -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
    })


def save(fig, name: str, ds: Optional[str] = None, paper: bool = False,
         formats: Sequence[str] = ("png", "pdf")) -> List[str]:
    if paper:
        d = C.paper_dir("figures")
    elif ds:
        d = C.results_dir(ds, "figures")
    else:
        d = C.cross_dir("figures")
    paths = []
    for ext in formats:
        p = os.path.join(d, "%s.%s" % (name, ext))
        fig.savefig(p)
        paths.append(p)
    return paths


def plot_time_channel(x: np.ndarray, fs: float, dx: Optional[float] = None,
                      title: str = "", ax=None, clip: float = 99.0,
                      cmap: str = "RdBu_r"):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    v = np.percentile(np.abs(x), clip) + 1e-12
    extent = [0, x.shape[1] / fs, x.shape[0] * (dx or 1), 0]
    im = ax.imshow(x, aspect="auto", cmap=cmap, vmin=-v, vmax=v,
                   extent=extent, interpolation="nearest")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Distance [m]" if dx else "Channel")
    ax.set_title(title)
    ax.grid(False)
    return im


def plot_traces(x: np.ndarray, fs: float, n: int = 6, title: str = "", ax=None):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    t = np.arange(x.shape[1]) / fs
    ch = np.unique(np.linspace(0, x.shape[0] - 1, min(n, x.shape[0])).astype(int))
    scale = np.percentile(np.abs(x), 99) + 1e-12
    for k, c in enumerate(ch):
        ax.plot(t, x[c] / scale + k, lw=0.6, color=PALETTE[k % len(PALETTE)])
    ax.set_yticks(range(len(ch)))
    ax.set_yticklabels(["ch %d" % c for c in ch])
    ax.set_xlabel("Time [s]")
    ax.set_title(title)
    return ax


def plot_psd(x: np.ndarray, fs: float, ax=None, label: str = "",
             band: Optional[Tuple[float, float]] = None, color=None):
    import matplotlib.pyplot as plt
    from scipy.signal import welch
    ax = ax or plt.gca()
    nper = int(min(1024, max(32, 2 ** int(np.log2(max(x.shape[-1] // 4, 32))))))
    f, p = welch(x, fs=fs, nperseg=min(nper, x.shape[-1]), axis=-1)
    p = p.reshape(-1, p.shape[-1]).mean(axis=0)
    ax.loglog(f[1:], p[1:], lw=1.0, label=label, color=color)
    if band:
        ax.axvspan(band[0], band[1], color="0.85", zorder=0)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("PSD")
    return ax


def plot_class_distribution(counts: Dict[str, int], ax=None, title: str = ""):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    keys = list(counts)
    ax.bar(range(len(keys)), [counts[k] for k in keys],
           color=[PALETTE[i % len(PALETTE)] for i in range(len(keys))])
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=45, ha="right")
    ax.set_ylabel("Windows")
    ax.set_title(title)
    return ax


def heatmap(matrix: np.ndarray, row_labels: Sequence[str], col_labels: Sequence[str],
            ax=None, cmap: str = SEQUENTIAL, title: str = "", fmt: str = "%.3f",
            cbar_label: str = "", annotate: bool = True, vmin=None, vmax=None):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title(title)
    ax.grid(False)
    if annotate:
        finite = matrix[np.isfinite(matrix)]
        mid = (finite.max() + finite.min()) / 2 if finite.size else 0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v = matrix[i, j]
                if not np.isfinite(v):
                    continue
                ax.text(j, i, fmt % v, ha="center", va="center", fontsize=7,
                        color="white" if v > mid else "black")
    cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    if cbar_label:
        cb.set_label(cbar_label)
    return im


def grouped_bars(df, x: str, y: str, hue: str, ax=None, title: str = "",
                 yerr: Optional[str] = None, ylabel: str = ""):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    xs = list(dict.fromkeys(df[x]))
    hs = list(dict.fromkeys(df[hue]))
    w = 0.8 / max(len(hs), 1)
    for k, h in enumerate(hs):
        sub = df[df[hue] == h].set_index(x).reindex(xs)
        pos = np.arange(len(xs)) + k * w - 0.4 + w / 2
        ax.bar(pos, sub[y].to_numpy(dtype=float), width=w, label=str(h),
               color=PALETTE[k % len(PALETTE)],
               yerr=sub[yerr].to_numpy(dtype=float) if yerr else None,
               capsize=2, error_kw=dict(lw=0.7))
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels(xs, rotation=30, ha="right")
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=min(len(hs), 4))
    return ax


def plot_confusion(cm: np.ndarray, classes: Sequence[str], ax=None,
                   title: str = "", normalize: bool = True):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    m = cm.astype(float)
    if normalize:
        m = m / np.clip(m.sum(axis=1, keepdims=True), 1, None)
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    ax.grid(False)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, ("%.2f" if normalize else "%d") % m[i, j],
                    ha="center", va="center", fontsize=6,
                    color="white" if m[i, j] > 0.5 * np.nanmax(m) else "black")
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    return im


def plot_corruption_curves(df, ax=None, title: str = "", metric: str = "test_primary"):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    for k, (name, sub) in enumerate(df.groupby("pipeline")):
        s = sub.groupby("level")[metric].mean().sort_index()
        ax.plot(s.index, s.to_numpy(), marker="o", ms=3, lw=1.2,
                label=str(name), color=PALETTE[k % len(PALETTE)])
    ax.set_xlabel("Corruption level")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend(fontsize=7)
    return ax


def plot_performance_vs_cost(df, x: str = "pipeline_s_per_window",
                             y: str = "test_primary", label: str = "label",
                             ax=None, title: str = ""):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    ax.scatter(df[x], df[y], s=28, c=[PALETTE[i % len(PALETTE)] for i in range(len(df))],
               zorder=3)
    for _, r in df.iterrows():
        ax.annotate(str(r[label]), (r[x], r[y]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Preprocessing cost per window [s]")
    ax.set_ylabel(y)
    ax.set_title(title)
    return ax


def annotate_caveat(ax, text: str) -> None:
    ax.text(0.99, -0.18, text, transform=ax.transAxes, ha="right", va="top",
            fontsize=6, color="0.35", style="italic")
