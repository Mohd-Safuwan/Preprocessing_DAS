from __future__ import annotations

import datetime as _dt
import glob
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import config as C
from . import io_das as io
from .cache import WindowWriter


def _channel_indices(n_available: int, n_keep: int) -> np.ndarray:
    if n_keep >= n_available:
        return np.arange(n_available)
    return np.unique(np.linspace(0, n_available - 1, n_keep).astype(np.int64))


def _fit_channels(x: np.ndarray, n_keep: int) -> np.ndarray:
    c = x.shape[0]
    if c == n_keep:
        return x
    if c > n_keep:
        return x[_channel_indices(c, n_keep)]
    reps = np.clip(np.arange(n_keep), 0, c - 1)
    return x[reps]


def _fit_samples(x: np.ndarray, n: int) -> np.ndarray:
    t = x.shape[-1]
    if t == n:
        return x
    if t > n:
        return x[..., :n]
    out = np.zeros(x.shape[:-1] + (n,), dtype=np.float32)
    out[..., :t] = x
    return out


def _stride_select(n_total: int, n_keep: Optional[int]) -> np.ndarray:
    if n_keep is None or n_keep >= n_total:
        return np.arange(n_total)
    return np.unique(np.linspace(0, n_total - 1, n_keep).astype(np.int64))


def _progress(it, total=None, desc=""):
    try:
        from tqdm.auto import tqdm
        return tqdm(it, total=total, desc=desc)
    except Exception:
        return it


def build_utah(overwrite: bool = False, limit_per_class: Optional[int] = None) -> "object":
    import pandas as pd
    cfg = C.get("Utah_2024")
    root = C.raw_dir("Utah_2024")
    cap = limit_per_class or cfg.max_per_class
    if C.SMOKE_TEST:
        cap = min(cap or 60, 60)

    picks: List[Tuple[str, str, int]] = []
    for folder, cls in (("Noise", "noise"), ("Microseismic", "microseismic")):
        files = sorted(glob.glob(os.path.join(root, folder, "*.sgy")))
        def _t(p):
            m = re.search(r"(\d{8}T\d{6})", os.path.basename(p))
            return m.group(1) if m else ""
        files.sort(key=_t)
        keep = _stride_select(len(files), cap)
        label = cfg.classes.index(cls)
        picks += [(files[i], cls, label) for i in keep]

    dec = int(round(cfg.native_fs / cfg.cache_fs))
    w = WindowWriter("Utah_2024", len(picks), cfg.n_channels, cfg.win_samples,
                     overwrite=overwrite)
    for path, cls, label in _progress(picks, total=len(picks), desc="Utah"):
        try:
            x, meta = io.read_segy(path)
        except Exception as exc:
            print("  skipped %s: %s" % (os.path.basename(path), exc))
            continue
        ch = _channel_indices(x.shape[0], cfg.n_channels)
        x = io.decimate_time(x[ch], dec)
        x = _fit_samples(_fit_channels(x, cfg.n_channels), cfg.win_samples)

        name = os.path.basename(path)
        m_ev = re.search(r"ev(\d+)", name)
        m_seg = re.match(r"(dassei-\d+-\d{8}T\d{6})_seg", name)
        t = meta.get("t0")
        if m_ev:
            group = "ev" + m_ev.group(1)
        elif m_seg:
            group = m_seg.group(1)
        else:
            group = "noiseblk_" + (t.strftime("%Y%m%dT%H%M")[:-1] + "0" if t else name)
        w.add(x, label=label, class_name=cls, group_id=group,
              session_id=t.strftime("%Y%m%d") if t else "unknown",
              location_id="FORGE",
              t_start_s=t.timestamp() if t else np.nan,
              t_utc=t.isoformat() if t else "",
              source_file=name, ch_start=int(ch[0]),
              ch_step=int(np.median(np.diff(ch))) if len(ch) > 1 else 1,
              sample_start=0)
    return w.close(meta=dict(segmentation_rule=(
        "Released 1.0 s cut-outs used as-is (events carry 500 ms pre-event "
        "context). Full 1496-channel aperture uniformly decimated to 256 "
        "channels; 4 kHz -> 1 kHz anti-aliased ingest decimation.")))


def build_das10(overwrite: bool = False, limit_per_class: Optional[int] = None) -> "object":
    cfg = C.get("DAS_10")
    root = os.path.join(C.raw_dir("DAS_10"), "Data")
    cap_files = limit_per_class or 200
    if C.SMOKE_TEST:
        cap_files = min(cap_files, 8)

    files: List[Tuple[str, str, int]] = []
    for cls in cfg.classes:
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            print("  missing class folder:", cdir)
            continue
        fl = sorted(glob.glob(os.path.join(cdir, "*.mat")))
        keep = _stride_select(len(fl), cap_files)
        files += [(fl[i], cls, cfg.classes.index(cls)) for i in keep]

    dec = int(round(cfg.native_fs / cfg.cache_fs))
    n_per_file = 5
    w = WindowWriter("DAS_10", len(files) * n_per_file, cfg.n_channels,
                     cfg.win_samples, overwrite=overwrite)
    for path, cls, label in _progress(files, total=len(files), desc="DAS-10"):
        try:
            x, _ = io.read_das10_mat(path)
        except Exception as exc:
            print("  skipped %s: %s" % (os.path.basename(path), exc))
            continue
        x = io.decimate_time(x, dec)
        x = _fit_channels(x, cfg.n_channels)
        rec = os.path.basename(path)[:-4]
        for k in range(n_per_file):
            s0 = k * cfg.hop_samples
            if s0 + cfg.win_samples > x.shape[1]:
                break
            w.add(x[:, s0:s0 + cfg.win_samples], label=label, class_name=cls,
                  group_id=rec,
                  session_id=rec, location_id="lab",
                  t_start_s=s0 / cfg.cache_fs, t_utc="",
                  source_file=os.path.basename(path), ch_start=0, ch_step=1,
                  sample_start=s0)
    return w.close(meta=dict(segmentation_rule=(
        "Native 5 s clips cut into five non-overlapping 1.0 s windows; all 10 "
        "channels retained; 20 kHz -> 5 kHz anti-aliased ingest decimation. "
        "Group id = source clip.")))


def build_xiamen(overwrite: bool = False, limit_per_class: Optional[int] = None) -> "object":
    cfg = C.get("Xiamen")
    root = os.path.join(C.raw_dir("Xiamen"), "Xiamen")
    cap = limit_per_class or cfg.max_per_class
    if C.SMOKE_TEST:
        cap = min(cap or 40, 40)

    dec_num = cfg.native_fs / cfg.cache_fs
    files: List[Tuple[str, str, int]] = []
    for cls in cfg.classes:
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            print("  missing class folder:", cdir)
            continue
        for p in sorted(glob.glob(os.path.join(cdir, "*.mat"))):
            files.append((p, cls, cfg.classes.index(cls)))

    est = 0
    for p, cls, _ in files:
        n = max(1, int(os.path.getsize(p) // 8))
        est += max(1, int(n / dec_num // max(1, cfg.hop_samples)) + 2)
    est = int(est * 1.3) + 16
    if cap:
        est = min(est, cap * len(cfg.classes))
    w = WindowWriter("Xiamen", est, cfg.n_channels, cfg.win_samples, overwrite=overwrite)

    per_class: Dict[str, int] = {c: 0 for c in cfg.classes}
    for path, cls, label in _progress(files, total=len(files), desc="Xiamen"):
        if cap and per_class[cls] >= cap:
            continue
        try:
            x, meta = io.read_xiamen_mat(path)
        except Exception as exc:
            print("  skipped %s: %s" % (os.path.basename(path), exc))
            continue
        x = io.resample_to(x, meta["fs"], cfg.cache_fs)
        rec = os.path.basename(path)[:-4]
        n = x.shape[1]
        starts = list(range(0, max(1, n - cfg.win_samples + 1), cfg.hop_samples))
        if not starts:
            starts = [0]
        for s0 in starts:
            if cap and per_class[cls] >= cap:
                break
            seg = _fit_samples(x[:, s0:s0 + cfg.win_samples], cfg.win_samples)
            w.add(seg, label=label, class_name=cls,
                  group_id=rec, session_id=rec, location_id="Xiamen",
                  t_start_s=s0 / cfg.cache_fs, t_utc="",
                  source_file=os.path.basename(path), ch_start=0, ch_step=1,
                  sample_start=s0)
            per_class[cls] += 1
    return w.close(meta=dict(segmentation_rule=(
        "2.0 s windows with a 1.0 s hop over each released trace; 8 kHz -> 4 kHz "
        "ingest decimation. Single channel: the archive distributes one extracted "
        "trace per event, not a channel gather. Group id = source file."),
        single_channel_caveat=(
            "N3 (channel-wise z-score) is mathematically identical to N2 here, and "
            "R2 (time-channel image) is replaced by a frame-stacked pseudo-image.")))


def _brno_curve_extent(cur: Dict[str, np.ndarray]) -> Tuple[float, float, float, float]:
    return (float(cur["y"].min()), float(cur["y"].max()),
            float(cur["x"].min()), float(cur["x"].max()))


def build_brno(overwrite: bool = False, limit_per_class: Optional[int] = None) -> "object":
    import pandas as pd
    cfg = C.get("Brno")
    cap = limit_per_class or cfg.max_per_class
    if C.SMOKE_TEST:
        cap = min(cap or 20, 20)
    half = cfg.n_channels // 2
    dec = int(round(cfg.native_fs / cfg.cache_fs))
    win_native = int(round(cfg.win_sec * cfg.native_fs))
    hop_native = int(round(cfg.hop_sec * cfg.native_fs))
    blk = io.BRNO_MASK_BLOCK

    recs = io.brno_recordings()
    plan: List[Dict] = []
    per_class: Dict[str, int] = {c: 0 for c in cfg.classes}

    for rec in recs:
        try:
            meta = io.read_brno_meta(rec["path"])
            ann = io.read_brno_annotation(rec)
        except Exception as exc:
            print("  skipped %s: %s" % (rec["name"], exc))
            continue
        n_t, n_c = meta["n_samples"], meta["n_channels"]
        cls = rec["cls"]
        loc = re.sub(r"[\d_].*$", "", rec["name"]) or "brno"

        for cname, cur in sorted(ann["curves"].items()):
            y0, y1, x0, x1 = _brno_curve_extent(cur)
            t0n, t1n = int(y0 * blk), int(y1 * blk) + blk
            order = np.argsort(cur["y"])
            ys, xs = cur["y"][order] * blk, cur["x"][order]
            for s0 in range(t0n, max(t0n + 1, t1n - win_native + 1), hop_native):
                if s0 + win_native > n_t:
                    break
                centre = float(np.interp(s0 + win_native / 2.0, ys, xs))
                c0 = int(np.clip(round(centre) - half, 0, max(0, n_c - cfg.n_channels)))
                plan.append(dict(path=rec["path"], name=rec["name"], cls=cls,
                                 label=cfg.classes.index(cls) if cls in cfg.classes else -1,
                                 s0=s0, c0=c0, group="%s|%s" % (rec["name"], cname),
                                 session=rec["name"], location=loc, t0=meta["t0"]))

        mask = ann["mask"]
        if mask is not None and mask.size:
            bg_label = cfg.classes.index("background")
            rng = np.random.default_rng(abs(hash(rec["name"])) % (2 ** 32))
            n_blocks = mask.shape[0]
            win_blocks = max(1, win_native // blk)
            cand = []
            for b0 in range(0, n_blocks - win_blocks, max(1, win_blocks)):
                for c0 in range(0, max(1, n_c - cfg.n_channels), cfg.n_channels):
                    if not mask[b0:b0 + win_blocks, c0:c0 + cfg.n_channels].any():
                        cand.append((b0 * blk, c0))
            rng.shuffle(cand)
            for s0, c0 in cand[:60]:
                if s0 + win_native > n_t:
                    continue
                plan.append(dict(path=rec["path"], name=rec["name"], cls="background",
                                 label=bg_label, s0=int(s0), c0=int(c0),
                                 group="%s|bg%06d_%04d" % (rec["name"], s0, c0),
                                 session=rec["name"], location=loc, t0=meta["t0"]))

    df = pd.DataFrame(plan)
    if df.empty:
        raise RuntimeError("No Brno windows could be planned - check the sidecar files.")
    keep_rows: List[int] = []
    for cls, sub in df.groupby("cls"):
        if cap is None or len(sub) <= cap:
            keep_rows += list(sub.index)
            continue
        groups = list(dict.fromkeys(sub["group"]))
        chosen, n = [], 0
        for g in groups:
            gi = sub.index[sub["group"] == g]
            if n + len(gi) > cap and chosen:
                break
            chosen += list(gi)
            n += len(gi)
        keep_rows += chosen
    df = df.loc[sorted(keep_rows)].sort_values(["path", "s0"]).reset_index(drop=True)

    w = WindowWriter("Brno", len(df), cfg.n_channels, cfg.win_samples, overwrite=overwrite)
    for _, r in _progress(df.iterrows(), total=len(df), desc="Brno"):
        try:
            blkdata = io.read_brno_block(r["path"], int(r["s0"]), int(r["s0"]) + win_native,
                                         int(r["c0"]), int(r["c0"]) + cfg.n_channels)
        except Exception as exc:
            print("  read failed %s @%d: %s" % (r["name"], r["s0"], exc))
            continue
        x = io.decimate_time(blkdata, dec)
        x = _fit_samples(_fit_channels(x, cfg.n_channels), cfg.win_samples)
        t_abs = r["t0"] + _dt.timedelta(seconds=int(r["s0"]) / cfg.native_fs)
        w.add(x, label=int(r["label"]), class_name=r["cls"], group_id=r["group"],
              session_id=r["session"], location_id=r["location"],
              t_start_s=t_abs.timestamp(), t_utc=t_abs.isoformat(),
              source_file=os.path.basename(r["path"]), ch_start=int(r["c0"]),
              ch_step=1, sample_start=int(r["s0"]))
    return w.close(meta=dict(segmentation_rule=(
        "2.0 s windows, 1.0 s hop, 128-channel aperture (~131 m) centred on the "
        "annotated event channel and tracking the annotation polyline; background "
        "windows drawn from mask-free regions of the same recordings; "
        "20 kHz -> 1 kHz ingest decimation. Group id = annotated event instance.")))


def build_brienz(overwrite: bool = False, limit: Optional[int] = None) -> "object":
    import pandas as pd
    cfg = C.get("Brienz")
    labels = io.brienz_labels().sort_values("t_start").reset_index(drop=True)
    files = io.brienz_file_index()
    if limit:
        labels = labels.iloc[_stride_select(len(labels), limit)]
    if C.SMOKE_TEST:
        labels = labels.iloc[_stride_select(len(labels), 60)]

    f_t0 = files["t0"].to_numpy()
    f_path = files["path"].to_numpy()
    f_end = f_t0 + np.timedelta64(int(io.BRIENZ_FILE_SECONDS * 1000), "ms")

    w = WindowWriter("Brienz", len(labels), cfg.n_channels, cfg.win_samples,
                     overwrite=overwrite)
    n_missing = 0
    cache_path, cache_arr = None, None

    for _, row in _progress(labels.iterrows(), total=len(labels), desc="Brienz"):
        t_start = np.datetime64(row["t_start"])
        need_end = t_start + np.timedelta64(int(cfg.win_sec * 1000), "ms")
        sel = np.where((f_t0 <= t_start) & (f_end > t_start))[0]
        if len(sel) == 0:
            n_missing += 1
            continue
        i0 = int(sel[0])

        chunks, got = [], 0
        j = i0
        while got < cfg.win_samples and j < len(f_path):
            if cache_path != f_path[j]:
                try:
                    cache_arr, _ = io.read_brienz_file(f_path[j])
                    cache_path = f_path[j]
                except Exception as exc:
                    print("  read failed %s: %s" % (f_path[j], exc))
                    break
            off_s = (t_start - f_t0[j]) / np.timedelta64(1, "s") if j == i0 else 0.0
            s0 = max(0, int(round(float(off_s) * cfg.cache_fs)))
            take = min(cfg.win_samples - got, cache_arr.shape[1] - s0)
            if take <= 0:
                break
            chunks.append(cache_arr[:, s0:s0 + take])
            got += take
            if j + 1 < len(f_path) and (f_t0[j + 1] - f_end[j]) > np.timedelta64(2, "s"):
                break
            j += 1
        if not chunks:
            n_missing += 1
            continue
        x = np.concatenate(chunks, axis=1)
        x = _fit_samples(_fit_channels(x, cfg.n_channels), cfg.win_samples)

        lab = int(row["label"])
        t_py = row["t_start"].to_pydatetime() if hasattr(row["t_start"], "to_pydatetime") \
            else row["t_start"]
        day = t_py.strftime("%Y%m%d")
        w.add(x, label=lab, class_name=cfg.classes[lab] if lab < len(cfg.classes) else str(lab),
              group_id=day,
              session_id=day, location_id="Brienz",
              t_start_s=t_py.timestamp(), t_utc=t_py.isoformat(),
              source_file=os.path.basename(str(f_path[i0])),
              ch_start=200, ch_step=1, sample_start=int(row["index"]))
    if n_missing:
        print("  %d labelled segments had no raw coverage and were dropped" % n_missing)
    return w.close(meta=dict(
        n_labels_without_raw=int(n_missing),
        segmentation_rule=(
            "Inherited segment grid: 512 samples (25.6 s) with a 409.6-sample "
            "(20.48 s) hop from 2023-05-16 12:50:00 UTC, channels 200-711 "
            "(800-2844 m), native 20 Hz kept. Group id = calendar day.")))


def _parse_channel_spec(spec: str) -> Tuple[float, float, int]:
    a, b, c = [float(v) for v in re.findall(r"-?\d+\.?\d*", str(spec))[:3]]
    return a, b, int(c)


def build_fin_whale(overwrite: bool = False) -> "object":
    import pandas as pd
    cfg = C.get("Fin_Whale")
    conf = io.fin_whale_config()
    root = os.path.join(C.raw_dir("Fin_Whale"), "data")

    plan: List[Dict] = []
    metas: Dict[str, Dict] = {}
    for _, rec in conf.iterrows():
        site = str(rec["dataset"])
        ann = pd.read_csv(os.path.join(root, str(rec["annotation_file"]).replace("/", os.sep)))
        c_start, c_stop, c_step = _parse_channel_spec(rec["selected_channels_m"])
        for _, a in ann.iterrows():
            path = os.path.join(root, str(a["File"]).replace("/", os.sep))
            if not os.path.exists(path):
                print("  missing fin-whale file:", path)
                continue
            meta = metas.get(path) or io.read_fin_whale_meta(path)
            metas[path] = meta
            pos = np.asarray(meta["positions"], dtype=np.float64)
            i0 = int(np.searchsorted(pos, c_start))
            i1 = int(min(np.searchsorted(pos, c_stop), meta["n_channels"] - 1))
            if i1 <= i0:
                print("  %s: selected range %g-%g m lies outside the cable "
                      "(%g-%g m); using the full cable instead"
                      % (site, c_start, c_stop, pos[0], pos[-1]))
                i0, i1 = 0, meta["n_channels"] - 1
            ch_all = np.arange(i0, i1 + 1, c_step, dtype=np.int64)
            x_m = pos[ch_all]
            if len(ch_all) < cfg.n_channels:
                print("  %s: only %d channels available for a %d-channel aperture"
                      % (site, len(ch_all), cfg.n_channels))

            apex = float(a["Whale apex (m)"])
            offset = float(a["Whale offset (m)"])
            t0 = float(a["Start time (s)"])
            toa = io.fin_whale_toa(x_m, apex, offset, t0)

            dur = meta["n_samples"] / meta["fs"]
            hop_ch = max(1, cfg.n_channels // 4)
            for c in range(0, max(1, len(ch_all) - cfg.n_channels + 1), hop_ch):
                sub = slice(c, c + cfg.n_channels)
                toa_sub = toa[sub]
                for tw in np.arange(0.0, max(cfg.win_sec, dur - cfg.win_sec + 1e-9),
                                    cfg.hop_sec):
                    tw_end = tw + cfg.win_sec
                    if tw_end > dur:
                        break
                    inside = np.mean((toa_sub >= tw) & (toa_sub < tw_end))
                    near = np.min(np.abs(np.concatenate(
                        [toa_sub - tw, toa_sub - tw_end])))
                    if inside >= 0.20:
                        label, cname = 1, "fin_whale_call"
                    elif inside == 0.0 and near > cfg.win_sec:
                        label, cname = 0, "background"
                    else:
                        continue
                    plan.append(dict(path=path, site=site, label=label, class_name=cname,
                                     ch=ch_all[sub], t0=float(tw),
                                     apex=apex, offset=offset, call_t0=t0,
                                     inside=float(inside)))

    df = pd.DataFrame(plan)
    if df.empty:
        raise RuntimeError("No fin-whale windows could be planned.")
    n_pos = int((df["label"] == 1).sum())
    rng = np.random.default_rng(0)
    neg = df.index[df["label"] == 0].to_numpy()
    if len(neg) > 4 * n_pos:
        drop = rng.choice(neg, size=len(neg) - 4 * n_pos, replace=False)
        df = df.drop(index=drop)
    if C.SMOKE_TEST:
        df = df.iloc[_stride_select(len(df), 80)]
    df = df.sort_values(["path", "t0"]).reset_index(drop=True)

    w = WindowWriter("Fin_Whale", len(df), cfg.n_channels, cfg.win_samples,
                     overwrite=overwrite)
    for _, r in _progress(df.iterrows(), total=len(df), desc="Fin whale"):
        meta = metas[r["path"]]
        s0 = int(round(r["t0"] * meta["fs"]))
        s1 = s0 + int(round(cfg.win_sec * meta["fs"]))
        if s1 > meta["n_samples"]:
            continue
        try:
            x = io.read_fin_whale_block(r["path"], meta, np.asarray(r["ch"]), s0, s1)
        except Exception as exc:
            print("  read failed %s: %s" % (os.path.basename(r["path"]), exc))
            continue
        x = io.resample_to(x, meta["fs"], cfg.cache_fs)
        x = _fit_samples(_fit_channels(x, cfg.n_channels), cfg.win_samples)
        ch = np.asarray(r["ch"])
        w.add(x, label=int(r["label"]), class_name=r["class_name"],
              group_id="%s|%s|%d" % (r["site"], os.path.basename(r["path"]), ch[0]),
              session_id="%s|%s" % (r["site"], os.path.basename(r["path"])),
              location_id=r["site"],
              t_start_s=float(r["t0"]), t_utc="",
              source_file=os.path.basename(r["path"]),
              ch_start=int(ch[0]), ch_step=int(ch[1] - ch[0]) if len(ch) > 1 else 1,
              sample_start=s0, toa_coverage=float(r["inside"]))
    return w.close(meta=dict(segmentation_rule=(
        "5.0 s windows with a 2.5 s hop and a 256-channel aperture stepped by 64 "
        "channels over the deployment's selected channel range; every site "
        "resampled to a common 100 Hz. Labels derived from the theoretical "
        "time-of-arrival hyperbola of the single annotated call per file "
        "(c = 1490 m/s, whale depth 30 m); ambiguous windows dropped."),
        label_caveat="Weak labels: one annotated call per file, three deployments."))


_BUILDERS = {
    "Utah_2024": build_utah,
    "DAS_10": build_das10,
    "Brno": build_brno,
    "Xiamen": build_xiamen,
    "Brienz": build_brienz,
    "Fin_Whale": build_fin_whale,
}


def build(ds: str, overwrite: bool = False, **kw) -> "object":
    if ds not in _BUILDERS:
        raise KeyError("No segmentation builder for %r" % ds)
    return _BUILDERS[ds](overwrite=overwrite, **kw)


def segmentation_table() -> "object":
    import pandas as pd
    rows = []
    for k in C.DATASET_KEYS:
        cfg = C.get(k)
        rows.append(dict(
            dataset=k, title=cfg.title,
            window_s=cfg.win_sec, hop_s=cfg.hop_sec,
            cache_fs_hz=cfg.cache_fs, native_fs_hz=cfg.native_fs,
            n_channels=cfg.n_channels,
            channel_spacing_m=cfg.dx_m,
            aperture_m=cfg.aperture_m,
            window_samples=cfg.win_samples,
            bandpass_hz="%.3g-%.3g" % cfg.bandpass,
            task=cfg.task, task_type=cfg.task_type,
            n_classes=cfg.n_classes,
        ))
    return pd.DataFrame(rows)
