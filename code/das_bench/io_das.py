from __future__ import annotations

import datetime as _dt
import glob
import json
import os
import re
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import config as C


_SEGY_BPS = {1: 4, 2: 4, 3: 2, 5: 4, 8: 1}


def read_segy_header(path: str) -> Dict:
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        fh.seek(3200)
        bh = fh.read(400)

    best = None
    for endian in ("<", ">"):
        ns = struct.unpack(endian + "H", bh[20:22])[0]
        dt_us = struct.unpack(endian + "H", bh[16:18])[0]
        fmt = struct.unpack(endian + "H", bh[24:26])[0]
        if ns == 0 or dt_us == 0 or fmt not in _SEGY_BPS:
            continue
        trace_bytes = 240 + ns * _SEGY_BPS[fmt]
        payload = size - 3600
        if payload <= 0 or payload % trace_bytes != 0:
            continue
        best = dict(
            endian=endian, ns=ns, dt_us=dt_us, fmt=fmt,
            trace_bytes=trace_bytes, n_traces=payload // trace_bytes,
            fs=1e6 / dt_us,
        )
        break
    if best is None:
        raise ValueError("Could not parse SEG-Y header of %s" % path)
    return best


def read_segy(path: str, ch_slice: Optional[slice] = None) -> Tuple[np.ndarray, Dict]:
    hdr = read_segy_header(path)
    endian, ns, fmt = hdr["endian"], hdr["ns"], hdr["fmt"]
    trace_bytes, n_traces = hdr["trace_bytes"], hdr["n_traces"]

    with open(path, "rb") as fh:
        fh.seek(3600)
        buf = np.frombuffer(fh.read(), dtype=np.uint8)
    raw = buf.reshape(n_traces, trace_bytes)

    payload = np.ascontiguousarray(raw[:, 240:])
    if fmt == 5:
        data = payload.view(endian + "f4")
    elif fmt == 2:
        data = payload.view(endian + "i4").astype(np.float32)
    elif fmt == 3:
        data = payload.view(endian + "i2").astype(np.float32)
    elif fmt == 1:
        data = _ibm_to_ieee(payload.view(endian + "u4"))
    else:
        raise ValueError("Unsupported SEG-Y format code %d" % fmt)

    data = np.asarray(data, dtype=np.float32)
    if ch_slice is not None:
        data = data[ch_slice]

    th = raw[0, :240].tobytes()
    year, day, hour, minute, sec = [
        struct.unpack(endian + "H", th[o:o + 2])[0] for o in (156, 158, 160, 162, 164)
    ]
    t0 = None
    if 1900 < year < 2200 and 1 <= day <= 366:
        try:
            t0 = (_dt.datetime(year, 1, 1, tzinfo=_dt.timezone.utc)
                  + _dt.timedelta(days=day - 1, hours=hour, minutes=minute, seconds=sec))
        except ValueError:
            t0 = None

    meta = dict(fs=hdr["fs"], n_traces=hdr["n_traces"], ns=ns, t0=t0, path=path)
    return np.ascontiguousarray(data), meta


def _ibm_to_ieee(ibm: np.ndarray) -> np.ndarray:
    sign = ((ibm >> 31) & 0x01).astype(np.int32)
    expo = ((ibm >> 24) & 0x7F).astype(np.int32)
    mant = (ibm & 0x00FFFFFF).astype(np.float64)
    out = (1 - 2 * sign) * mant * np.power(16.0, expo - 64) / float(1 << 24)
    return out.astype(np.float32)


def read_das10_mat(path: str) -> Tuple[np.ndarray, Dict]:
    import scipy.io as sio
    d = sio.loadmat(path)
    key = "dem" if "dem" in d else [k for k in d if not k.startswith("__")][0]
    a = np.asarray(d[key], dtype=np.float32)
    if a.ndim != 2:
        raise ValueError("Unexpected DAS-10 array shape %s in %s" % (a.shape, path))
    if a.shape[0] < a.shape[1]:
        data = a
    else:
        data = a.T
    cfg = C.get("DAS_10")
    return np.ascontiguousarray(data), dict(fs=cfg.native_fs, path=path, var=key)


def read_xiamen_mat(path: str) -> Tuple[np.ndarray, Dict]:
    import scipy.io as sio
    d = sio.loadmat(path)
    sig = np.asarray(d["signal"], dtype=np.float32).reshape(1, -1)
    fs = float(np.asarray(d["sampling_rate"]).ravel()[0])
    n0 = int(np.asarray(d["original_length"]).ravel()[0]) if "original_length" in d else sig.shape[1]
    return np.ascontiguousarray(sig), dict(fs=fs, original_length=n0, path=path)


BRNO_MASK_BLOCK = 2048


def brno_recordings() -> List[Dict]:
    root = os.path.join(C.raw_dir("Brno"), "data")
    out = []
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for h5 in sorted(glob.glob(os.path.join(cdir, "*.h5"))):
            stem = h5[:-3]
            out.append(dict(
                path=h5,
                json=stem + ".json" if os.path.exists(stem + ".json") else None,
                npy=stem + ".npy" if os.path.exists(stem + ".npy") else None,
                cls=cls,
                name=os.path.basename(stem),
            ))
    return out


def read_brno_meta(path: str) -> Dict:
    import h5py
    with h5py.File(path, "r") as f:
        acq = f["Acquisition"]
        raw = f["Acquisition/Raw[0]"]
        ds = raw["RawData"]
        t = raw["RawDataTime"]
        meta = dict(
            shape=tuple(ds.shape),
            n_samples=int(ds.shape[0]),
            n_channels=int(ds.shape[1]),
            fs=float(raw.attrs.get("OutputDataRate", 20000.0)),
            dx=float(acq.attrs.get("SpatialSamplingInterval", 1.0209523)),
            pulse_rate=float(acq.attrs.get("PulseRate", np.nan)),
            t0_us=int(t[0]),
            path=path,
        )
    meta["duration_s"] = meta["n_samples"] / meta["fs"]
    meta["t0"] = _dt.datetime.fromtimestamp(meta["t0_us"] / 1e6, tz=_dt.timezone.utc)
    return meta


def read_brno_block(path: str, t0: int, t1: int, ch0: int, ch1: int) -> np.ndarray:
    import h5py
    with h5py.File(path, "r") as f:
        blk = f["Acquisition/Raw[0]/RawData"][t0:t1, ch0:ch1]
    return np.ascontiguousarray(np.asarray(blk, dtype=np.float32).T)


def read_brno_annotation(rec: Dict) -> Dict:
    mask = np.load(rec["npy"]) if rec["npy"] else None
    curves: Dict[str, Dict[str, np.ndarray]] = {}
    shape = None
    if rec["json"]:
        with open(rec["json"], "r", encoding="utf-8") as f:
            j = json.load(f)
        shape = tuple(j.get("shape", ())) or None
        for k, v in j.items():
            if k == "shape" or not isinstance(v, dict):
                continue
            curves[k] = dict(x=np.asarray(v["x"], dtype=float),
                             y=np.asarray(v["y"], dtype=float))
    return dict(mask=mask, curves=curves, shape=shape)


BRIENZ_T_START = _dt.datetime(2023, 5, 16, 12, 50, 0)
BRIENZ_FS = 20.0
BRIENZ_SEGMENT = 512
BRIENZ_HOP = 409.6
BRIENZ_FILE_SECONDS = 300.0


def brienz_file_index() -> "object":
    import pandas as pd
    root = os.path.join(C.raw_dir("Brienz"), "data", "raw_data")
    rows = []
    for day in sorted(os.listdir(root)):
        ddir = os.path.join(root, day)
        if not os.path.isdir(ddir):
            continue
        for fn in sorted(os.listdir(ddir)):
            m = re.search(r"_(\d{8})_(\d{6}\.\d+)\.h5$", fn)
            if not m:
                continue
            t = _dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S.%f")
            rows.append(dict(path=os.path.join(ddir, fn), day=day, t0=t))
    df = pd.DataFrame(rows).sort_values("t0").reset_index(drop=True)
    return df


def read_brienz_file(path: str) -> Tuple[np.ndarray, Dict]:
    import h5py
    with h5py.File(path, "r") as f:
        tr = np.asarray(f["Traces"][...], dtype=np.float32)
        dist = np.asarray(f["Distance"][...], dtype=np.float64).ravel()
    return np.ascontiguousarray(tr.T), dict(fs=BRIENZ_FS, distance=dist, path=path)


def brienz_labels() -> "object":
    import pandas as pd
    p = os.path.join(C.raw_dir("Brienz"), "data", "input", "labels.csv")
    df = pd.read_csv(p)
    df["t_start"] = [BRIENZ_T_START + _dt.timedelta(seconds=i * BRIENZ_HOP / BRIENZ_FS)
                     for i in df["index"].to_numpy()]
    return df


FIN_C_WATER = 1490.0
FIN_WHALE_DEPTH = 30.0


def fin_whale_config() -> "object":
    import pandas as pd
    p = os.path.join(C.raw_dir("Fin_Whale"), "data", "dataset_config.csv")
    df = pd.read_csv(p)
    df["root"] = os.path.join(C.raw_dir("Fin_Whale"), "data")
    return df


def read_fin_whale_meta(path: str) -> Dict:
    import h5py
    with h5py.File(path, "r") as f:
        if "Acquisition" in f:
            acq = f["Acquisition"]
            raw = f["Acquisition/Raw[0]"]
            ds = raw["RawData"]
            dx = float(acq.attrs["SpatialSamplingInterval"])
            n_ch = int(ds.shape[0])
            return dict(
                vendor="optasense",
                fs=float(raw.attrs["OutputDataRate"]),
                dx=dx,
                positions=np.arange(n_ch, dtype=np.float64) * dx,
                gauge_length=float(acq.attrs.get("GaugeLength", np.nan)),
                n_channels=n_ch,
                n_samples=int(ds.shape[1]),
                scale=2.0 * np.pi / 2 ** 16,
                path=path,
            )
        ds = f["data"]
        dt = float(f["header/dt"][()])
        pos = np.asarray(f["cableSpec/sensorDistances"][...], dtype=np.float64).ravel()
        n_ch = int(ds.shape[1])
        pos = pos[:n_ch] if len(pos) >= n_ch else np.arange(n_ch) * float(f["header/dx"][()])
        dx = float(np.median(np.diff(pos))) if len(pos) > 1 else float(f["header/dx"][()])
        return dict(
            vendor="asn",
            fs=1.0 / dt,
            dx=dx,
            positions=pos,
            raw_dx=float(f["header/dx"][()]),
            gauge_length=float(np.asarray(f["header/gaugeLength"][()]).ravel()[0]),
            n_channels=n_ch,
            n_samples=int(ds.shape[0]),
            scale=float(f["header/dataScale"][()]),
            t0=float(f["header/time"][()]),
            path=path,
        )


def read_fin_whale_block(path: str, meta: Dict, ch_idx: np.ndarray,
                         t0: int, t1: int) -> np.ndarray:
    import h5py
    ch_idx = np.asarray(ch_idx, dtype=np.int64)
    with h5py.File(path, "r") as f:
        if meta["vendor"] == "optasense":
            ds = f["Acquisition/Raw[0]/RawData"]
            blk = ds[ch_idx.min():ch_idx.max() + 1, t0:t1]
            blk = blk[ch_idx - ch_idx.min()]
        else:
            ds = f["data"]
            blk = ds[t0:t1, ch_idx.min():ch_idx.max() + 1]
            blk = blk[:, ch_idx - ch_idx.min()].T
    return np.ascontiguousarray(np.asarray(blk, dtype=np.float32) * meta["scale"])


def fin_whale_toa(x_m: np.ndarray, apex_m: float, offset_m: float,
                  t0_s: float, c: float = FIN_C_WATER) -> np.ndarray:
    r = np.sqrt(offset_m ** 2 + FIN_WHALE_DEPTH ** 2 + (np.asarray(x_m) - apex_m) ** 2)
    return t0_s + r / c


def read_fin_whale_positions(path: str) -> np.ndarray:
    return np.loadtxt(path)


def decimate_time(x: np.ndarray, factor: int, demean: bool = False) -> np.ndarray:
    if factor <= 1:
        return np.asarray(x, dtype=np.float32)
    if demean:
        x = np.asarray(x, dtype=np.float64)
        m = x.mean(axis=-1, keepdims=True)
        return np.ascontiguousarray((decimate_time(x - m, factor) + m).astype(np.float32))
    from scipy.signal import decimate
    out = x
    rem = int(factor)
    for q in _factorise(rem):
        out = decimate(out, q, ftype="fir", axis=-1, zero_phase=True)
    return np.ascontiguousarray(np.asarray(out, dtype=np.float32))


def _factorise(q: int, max_step: int = 10) -> List[int]:
    steps = []
    while q > 1:
        s = min(q, max_step)
        while q % s != 0 and s > 1:
            s -= 1
        if s == 1:
            steps.append(q)
            break
        steps.append(s)
        q //= s
    return steps


def resample_to(x: np.ndarray, fs_in: float, fs_out: float,
                demean: bool = False) -> np.ndarray:
    if abs(fs_in - fs_out) < 1e-9:
        return np.asarray(x, dtype=np.float32)
    ratio = fs_in / fs_out
    if abs(ratio - round(ratio)) < 1e-9:
        return decimate_time(x, int(round(ratio)), demean=demean)
    from scipy.signal import resample_poly
    from fractions import Fraction
    fr = Fraction(fs_out / fs_in).limit_denominator(1000)
    m = 0.0
    if demean:
        x = np.asarray(x, dtype=np.float64)
        m = x.mean(axis=-1, keepdims=True)
        x = x - m
    out = resample_poly(x, fr.numerator, fr.denominator, axis=-1) + m
    return np.ascontiguousarray(np.asarray(out, dtype=np.float32))
