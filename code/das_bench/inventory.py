from __future__ import annotations

import datetime as _dt
import glob
import os
import re
from typing import Dict, List, Optional

import numpy as np

from . import config as C
from . import io_das as io

_COMMON = ["dataset", "path", "file", "class_name", "size_mb", "readable", "error"]


def _row(ds: str, path: str, cls: str, **extra) -> Dict:
    r = dict(dataset=ds, path=path, file=os.path.basename(path), class_name=cls,
             size_mb=os.path.getsize(path) / 1e6, readable=True, error="")
    r.update(extra)
    return r


def inventory_utah(probe_every: int = 50) -> "object":
    import pandas as pd
    root = C.raw_dir("Utah_2024")
    rows: List[Dict] = []
    for folder, cls in (("Microseismic", "microseismic"), ("Noise", "noise")):
        files = sorted(glob.glob(os.path.join(root, folder, "*.sgy")))
        for i, p in enumerate(files):
            name = os.path.basename(p)
            m_ev = re.search(r"ev(\d+)", name)
            m_seg = re.match(r"(dassei-\d+-\d{8}T\d{6})_seg(\d+)", name)
            m_t = re.search(r"(\d{8}T\d{6})", name)
            t = (_dt.datetime.strptime(m_t.group(1), "%Y%m%dT%H%M%S")
                 if m_t else None)
            if m_ev:
                group = "ev" + m_ev.group(1)
            elif m_seg:
                group = m_seg.group(1)
            else:
                group = "noiseblk_" + (t.strftime("%Y%m%dT%H%M")[:-1] + "0" if t else name)
            r = _row("Utah_2024", p, cls, group_id=group,
                     session_id=t.strftime("%Y%m%d") if t else "unknown",
                     location_id="FORGE", t_utc=t)
            if i % probe_every == 0:
                try:
                    h = io.read_segy_header(p)
                    r.update(fs=h["fs"], n_channels=h["n_traces"], n_samples=h["ns"],
                             duration_s=h["ns"] / h["fs"], endian=h["endian"])
                except Exception as exc:
                    r.update(readable=False, error=str(exc))
            rows.append(r)
    return pd.DataFrame(rows)


def inventory_das10(probe_every: int = 25) -> "object":
    import pandas as pd
    root = os.path.join(C.raw_dir("DAS_10"), "Data")
    rows: List[Dict] = []
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for i, p in enumerate(sorted(glob.glob(os.path.join(cdir, "*.mat")))):
            r = _row("DAS_10", p, cls, group_id=os.path.basename(p)[:-4],
                     session_id=cls, location_id="lab", t_utc=None)
            if i % probe_every == 0:
                try:
                    x, m = io.read_das10_mat(p)
                    r.update(fs=m["fs"], n_channels=x.shape[0], n_samples=x.shape[1],
                             duration_s=x.shape[1] / m["fs"],
                             std=float(x.std()), absmax=float(np.abs(x).max()))
                except Exception as exc:
                    r.update(readable=False, error=str(exc))
            rows.append(r)
    return pd.DataFrame(rows)


def inventory_xiamen() -> "object":
    import pandas as pd
    root = os.path.join(C.raw_dir("Xiamen"), "Xiamen")
    rows: List[Dict] = []
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for p in sorted(glob.glob(os.path.join(cdir, "*.mat"))):
            r = _row("Xiamen", p, cls, group_id=os.path.basename(p)[:-4],
                     session_id=cls, location_id="Xiamen", t_utc=None)
            try:
                x, m = io.read_xiamen_mat(p)
                r.update(fs=m["fs"], n_channels=x.shape[0], n_samples=x.shape[1],
                         duration_s=x.shape[1] / m["fs"],
                         std=float(x.std()), absmax=float(np.abs(x).max()))
            except Exception as exc:
                r.update(readable=False, error=str(exc))
            rows.append(r)
    return pd.DataFrame(rows)


def inventory_brno() -> "object":
    import pandas as pd
    rows: List[Dict] = []
    for rec in io.brno_recordings():
        r = _row("Brno", rec["path"], rec["cls"],
                 group_id=rec["name"], session_id=rec["name"],
                 location_id=re.sub(r"\d.*$", "", rec["name"].split("_")[0]) or "brno")
        try:
            m = io.read_brno_meta(rec["path"])
            ann = io.read_brno_annotation(rec)
            r.update(fs=m["fs"], n_channels=m["n_channels"], n_samples=m["n_samples"],
                     duration_s=m["duration_s"], dx=m["dx"], t_utc=m["t0"],
                     n_events=len(ann["curves"]),
                     mask_positive_frac=(float(ann["mask"].mean())
                                         if ann["mask"] is not None else np.nan),
                     has_json=rec["json"] is not None, has_npy=rec["npy"] is not None)
        except Exception as exc:
            r.update(readable=False, error=str(exc))
        rows.append(r)
    return pd.DataFrame(rows)


def inventory_brienz(probe_every: int = 200) -> "object":
    import pandas as pd
    files = io.brienz_file_index()
    rows: List[Dict] = []
    for i, rec in files.iterrows():
        p = rec["path"]
        r = _row("Brienz", p, "raw", group_id=rec["day"], session_id=rec["day"],
                 location_id="Brienz", t_utc=rec["t0"])
        if i % probe_every == 0:
            try:
                x, m = io.read_brienz_file(p)
                r.update(fs=m["fs"], n_channels=x.shape[0], n_samples=x.shape[1],
                         duration_s=x.shape[1] / m["fs"],
                         dist_min=float(m["distance"].min()),
                         dist_max=float(m["distance"].max()),
                         std=float(x.std()))
            except Exception as exc:
                r.update(readable=False, error=str(exc))
        rows.append(r)
    return pd.DataFrame(rows)


def inventory_fin_whale() -> "object":
    import pandas as pd
    cfgdf = io.fin_whale_config()
    rows: List[Dict] = []
    for _, rec in cfgdf.iterrows():
        p = os.path.join(rec["root"], rec["das_data_file"].replace("/", os.sep))
        r = _row("Fin_Whale", p, "raw", group_id=rec["dataset"],
                 session_id=rec["dataset"], location_id=rec["dataset"], t_utc=None)
        try:
            m = io.read_fin_whale_meta(p)
            r.update(fs=m["fs"], n_channels=m["n_channels"], n_samples=m["n_samples"],
                     duration_s=m["n_samples"] / m["fs"], dx=m["dx"],
                     gauge_length=m.get("gauge_length"), vendor=m["vendor"],
                     interrogator=rec["interrogator"],
                     selected_channels_m=rec["selected_channels_m"])
        except Exception as exc:
            r.update(readable=False, error=str(exc))
        rows.append(r)
    return pd.DataFrame(rows)


_BUILDERS = {
    "Utah_2024": inventory_utah,
    "DAS_10": inventory_das10,
    "Brno": inventory_brno,
    "Xiamen": inventory_xiamen,
    "Brienz": inventory_brienz,
    "Fin_Whale": inventory_fin_whale,
}


def build(ds: str, **kw) -> "object":
    return _BUILDERS[ds](**kw)


def save(ds: str, df: "object") -> str:
    out = os.path.join(C.results_dir(ds, "exp0_exploration"), "inventory.csv")
    df.to_csv(out, index=False)
    return out


def load(ds: str) -> "object":
    import pandas as pd
    return pd.read_csv(os.path.join(C.results_dir(ds, "exp0_exploration"), "inventory.csv"))


def summarise(df: "object") -> Dict:
    import pandas as pd
    ds = str(df["dataset"].iloc[0])
    cfg = C.get(ds)
    probed = df[df["fs"].notna()] if "fs" in df.columns else df.iloc[0:0]
    dur = (probed["duration_s"].dropna() if "duration_s" in probed.columns
           else pd.Series(dtype=float))
    return dict(
        dataset=ds,
        title=cfg.title,
        application=cfg.application,
        task=cfg.task,
        task_type=cfg.task_type,
        n_files=int(len(df)),
        n_unreadable=int((~df["readable"].astype(bool)).sum()),
        n_classes=int(cfg.n_classes),
        n_file_level_classes=int(df["class_name"].nunique()),
        total_gb=float(df["size_mb"].sum() / 1000.0),
        native_fs=float(probed["fs"].median()) if len(probed) else cfg.native_fs,
        n_channels=(int(probed["n_channels"].median())
                    if len(probed) and "n_channels" in probed.columns
                    and probed["n_channels"].notna().any() else cfg.n_channels),
        duration_s_median=float(dur.median()) if len(dur) else np.nan,
        duration_s_total=float(dur.sum()) if len(dur) else np.nan,
        n_groups=int(df["group_id"].nunique()) if "group_id" in df else np.nan,
        n_sessions=int(df["session_id"].nunique()) if "session_id" in df else np.nan,
    )


def integrity_report(df: "object") -> Dict:
    import pandas as pd
    dup_name = df["file"].duplicated().sum()
    empty = int((df["size_mb"] <= 0).sum())
    size_dup = int(df.duplicated(subset=["class_name", "size_mb"]).sum())
    return dict(
        n_files=int(len(df)),
        n_unreadable=int((~df["readable"].astype(bool)).sum()),
        n_empty=empty,
        n_duplicate_names=int(dup_name),
        n_same_class_and_size=size_dup,
        errors=sorted(set(e for e in df["error"].astype(str) if e and e != "nan")),
    )
