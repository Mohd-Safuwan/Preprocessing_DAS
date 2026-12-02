from __future__ import annotations

import glob
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import config as C
from . import io_das as io


def example_records(ds: str, n: int = 3, seed: int = 0) -> List[Dict]:
    rng = np.random.default_rng(seed)
    cfg = C.get(ds)
    out: List[Dict] = []

    if ds == "Utah_2024":
        root = C.raw_dir(ds)
        for folder, cls in (("Microseismic", "microseismic"), ("Noise", "noise")):
            files = sorted(glob.glob(os.path.join(root, folder, "*.sgy")))
            for p in rng.choice(files, size=min(n, len(files)), replace=False):
                x, m = io.read_segy(str(p))
                out.append(dict(x=x, fs=m["fs"], dx=cfg.dx_m, class_name=cls,
                                name=os.path.basename(str(p)), path=str(p)))

    elif ds == "DAS_10":
        root = os.path.join(C.raw_dir(ds), "Data")
        for cls in sorted(os.listdir(root))[:n]:
            files = sorted(glob.glob(os.path.join(root, cls, "*.mat")))
            if not files:
                continue
            p = str(rng.choice(files))
            x, m = io.read_das10_mat(p)
            out.append(dict(x=x, fs=m["fs"], dx=None, class_name=cls,
                            name=os.path.basename(p), path=p))

    elif ds == "Xiamen":
        root = os.path.join(C.raw_dir(ds), "Xiamen")
        for cls in sorted(os.listdir(root))[:n]:
            files = sorted(glob.glob(os.path.join(root, cls, "*.mat")))
            if not files:
                continue
            p = str(rng.choice(files))
            x, m = io.read_xiamen_mat(p)
            out.append(dict(x=x, fs=m["fs"], dx=None, class_name=cls,
                            name=os.path.basename(p), path=p))

    elif ds == "Brno":
        recs = io.brno_recordings()
        seen = set()
        for rec in recs:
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
            x = io.read_brno_block(rec["path"], s0, min(s0 + dur, meta["n_samples"]),
                                   c0, min(c0 + cfg.n_channels, meta["n_channels"]))
            x = io.decimate_time(x, int(meta["fs"] / cfg.cache_fs))
            out.append(dict(x=x, fs=cfg.cache_fs, dx=meta["dx"], class_name=rec["cls"],
                            name=rec["name"], path=rec["path"],
                            n_events=len(ann["curves"])))

    elif ds == "Brienz":
        labels = io.brienz_labels()
        files = io.brienz_file_index()
        for lab in sorted(labels["label"].unique())[:n]:
            sub = labels[labels["label"] == lab]
            row = sub.iloc[len(sub) // 2]
            t = np.datetime64(row["t_start"])
            k = int(np.searchsorted(files["t0"].to_numpy(), t) - 1)
            k = int(np.clip(k, 0, len(files) - 1))
            x, m = io.read_brienz_file(files["path"].iloc[k])
            out.append(dict(x=x, fs=m["fs"], dx=cfg.dx_m,
                            class_name=cfg.classes[int(lab)] if int(lab) < len(cfg.classes)
                            else str(lab),
                            name=os.path.basename(files["path"].iloc[k]),
                            path=files["path"].iloc[k], distance=m["distance"]))

    elif ds == "Fin_Whale":
        conf = io.fin_whale_config()
        root = os.path.join(C.raw_dir(ds), "data")
        for _, rec in conf.iterrows():
            p = os.path.join(root, str(rec["das_data_file"]).replace("/", os.sep))
            if not os.path.exists(p):
                continue
            m = io.read_fin_whale_meta(p)
            pos = np.asarray(m["positions"])
            ch = np.arange(0, m["n_channels"], 8)[:512]
            ns = int(min(m["n_samples"], 10 * m["fs"]))
            x = io.read_fin_whale_block(p, m, ch, 0, ns)
            x = io.resample_to(x, m["fs"], cfg.cache_fs)
            out.append(dict(x=x, fs=cfg.cache_fs, dx=float(np.median(np.diff(pos))) * 8,
                            class_name=str(rec["dataset"]), name=os.path.basename(p),
                            path=p, vendor=m["vendor"], native_fs=m["fs"]))
    else:
        raise KeyError(ds)

    return out[:max(n, 1) * 2]


def spectral_summary(x: np.ndarray, fs: float,
                     n_peaks: int = 3) -> Dict[str, float]:
    from scipy.signal import welch
    nper = int(min(4096, max(64, 2 ** int(np.log2(max(x.shape[-1] // 4, 64))))))
    f, p = welch(x, fs=fs, nperseg=min(nper, x.shape[-1]), axis=-1)
    p = p.reshape(-1, p.shape[-1]).mean(axis=0)
    p[0] = 0.0
    total = p.sum() + 1e-30
    cdf = np.cumsum(p) / total
    peaks = f[np.argsort(-p)[:n_peaks]]
    return dict(
        dominant_hz=float(f[int(np.argmax(p))]),
        centroid_hz=float((f * p).sum() / total),
        f05_hz=float(f[int(np.searchsorted(cdf, 0.05))]),
        f95_hz=float(f[int(np.searchsorted(cdf, 0.95))]),
        peak_hz=", ".join("%.3g" % v for v in peaks),
        nyquist_hz=float(fs / 2),
    )


def amplitude_summary(x: np.ndarray) -> Dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return dict(
        mean=float(a.mean()), std=float(a.std()),
        p01=float(np.percentile(a, 1)), p99=float(np.percentile(a, 99)),
        absmax=float(np.abs(a).max()),
        kurtosis=float(((a - a.mean()) ** 4).mean() / (a.var() ** 2 + 1e-30)),
        rms=float(np.sqrt((a ** 2).mean())),
        n_zero=int((a == 0).sum()), n_nonfinite=int((~np.isfinite(a)).sum()),
    )


def separability_check(store, by: str = "class_name") -> "object":
    import pandas as pd
    rows = []
    m = store.manifest
    for cls, sub in m.groupby(by):
        idx = sub.index.to_numpy()[:200]
        X = store.load(idx)
        rows.append(dict(
            **{by: cls}, n=len(sub),
            rms_median=float(np.median(np.sqrt((X.astype(np.float64) ** 2).mean(axis=(1, 2))))),
            rms_iqr=float(np.subtract(*np.percentile(
                np.sqrt((X.astype(np.float64) ** 2).mean(axis=(1, 2))), [75, 25]))),
            absmax_median=float(np.median(np.abs(X).max(axis=(1, 2)))),
        ))
    df = pd.DataFrame(rows)
    if len(df) > 1:
        df["rms_ratio_to_min"] = df["rms_median"] / df["rms_median"].min()
    return df


def amplitude_only_auc(store) -> float:
    from sklearn.metrics import roc_auc_score
    n = min(len(store), 1500)
    idx = store.subset_indices(n, seed=0)
    X = store.load(idx)
    rms = np.sqrt((X.astype(np.float64) ** 2).mean(axis=(1, 2)))
    y = store.y[idx]
    if store.task_type == "binary":
        return float(roc_auc_score(y, rms)) if len(np.unique(y)) > 1 else float("nan")
    try:
        return float(roc_auc_score(y, np.column_stack([rms] * len(np.unique(y))),
                                   multi_class="ovr"))
    except Exception:
        return float("nan")


def das10_sampling_rate_evidence(n_files: int = 12) -> Dict:
    cfg = C.get("DAS_10")
    root = os.path.join(C.raw_dir("DAS_10"), "Data")
    classes = sorted(os.listdir(root))
    rows = []
    for cls in classes[:n_files]:
        files = sorted(glob.glob(os.path.join(root, cls, "*.mat")))
        if not files:
            continue
        x, _ = io.read_das10_mat(files[0])
        s = spectral_summary(x, cfg.native_fs)
        rows.append(dict(class_name=cls, n_samples=x.shape[1],
                         duration_s_if_assumed=x.shape[1] / cfg.native_fs, **s))
    import pandas as pd
    df = pd.DataFrame(rows)
    return dict(assumed_fs=cfg.native_fs, table=df,
                note=("If f95 sits far below Nyquist for every class the assumed "
                      "rate is too high; if energy is still rising at Nyquist it "
                      "is too low."))
