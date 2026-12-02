from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config as C

WINDOWS_NPY = "windows.npy"
MANIFEST_CSV = "manifest.csv"
META_JSON = "meta.json"

MANIFEST_COLUMNS = [
    "window_id", "label", "class_name", "group_id", "session_id", "location_id",
    "t_start_s", "t_utc", "source_file", "ch_start", "ch_step", "sample_start",
]


class WindowWriter:
    def __init__(self, ds: str, n_windows: int, n_channels: int, n_samples: int,
                 overwrite: bool = False):
        self.ds = ds
        self.dir = C.cache_dir(ds)
        self.path = os.path.join(self.dir, WINDOWS_NPY)
        if os.path.exists(self.path) and not overwrite:
            raise FileExistsError(
                "%s already exists. Pass overwrite=True to rebuild the cache." % self.path)
        self.shape = (n_windows, n_channels, n_samples)
        self.arr = np.lib.format.open_memmap(
            self.path, mode="w+", dtype=np.float32, shape=self.shape)
        self.rows: List[Dict] = []
        self.n = 0

    def add(self, window: np.ndarray, **row) -> int:
        if self.n >= self.shape[0]:
            raise IndexError("WindowWriter is full (%d windows)" % self.shape[0])
        w = np.asarray(window, dtype=np.float32)
        if w.shape != self.shape[1:]:
            raise ValueError("Window %d has shape %s, expected %s"
                             % (self.n, w.shape, self.shape[1:]))
        if not np.all(np.isfinite(w)):
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        self.arr[self.n] = w
        row.setdefault("window_id", self.n)
        self.rows.append(row)
        self.n += 1
        return self.n - 1

    def close(self, meta: Optional[Dict] = None) -> "object":
        import pandas as pd
        self.arr.flush()
        if self.n < self.shape[0]:
            del self.arr
            full = np.load(self.path, mmap_mode="r")
            trimmed = np.lib.format.open_memmap(
                self.path + ".tmp", mode="w+", dtype=np.float32,
                shape=(self.n,) + self.shape[1:])
            step = 256
            for i in range(0, self.n, step):
                end = min(i + step, self.n)
                trimmed[i:end] = full[i:end]
            trimmed.flush()
            del trimmed, full
            os.replace(self.path + ".tmp", self.path)
            self.shape = (self.n,) + self.shape[1:]
        else:
            del self.arr

        df = pd.DataFrame(self.rows)
        for col in MANIFEST_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        ordered = MANIFEST_COLUMNS + [c for c in df.columns if c not in MANIFEST_COLUMNS]
        df = df[ordered]
        df.to_csv(os.path.join(self.dir, MANIFEST_CSV), index=False)

        cfg = C.get(self.ds)
        payload = dict(cfg.to_dict())
        payload.update(
            n_windows=int(self.n),
            window_shape=list(self.shape[1:]),
            built_with="das_bench.cache.WindowWriter",
        )
        if meta:
            payload.update(meta)
        with open(os.path.join(self.dir, META_JSON), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        return df


class WindowStore:
    def __init__(self, ds: str):
        import pandas as pd
        self.ds = ds
        self.cfg = C.get(ds)
        self.dir = C.cache_dir(ds)
        path = os.path.join(self.dir, WINDOWS_NPY)
        if not os.path.exists(path):
            raise FileNotFoundError(
                "No cache for %s. Run notebook 02 (Experiment 0 segmentation) first: %s"
                % (ds, path))
        self.X = np.load(path, mmap_mode="r")
        self.manifest = pd.read_csv(os.path.join(self.dir, MANIFEST_CSV))
        with open(os.path.join(self.dir, META_JSON), "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.y = self.manifest["label"].to_numpy(dtype=np.int64)
        self.groups = self.manifest["group_id"].astype(str).to_numpy()

    def __len__(self) -> int:
        return int(self.X.shape[0])

    @property
    def shape(self):
        return tuple(self.X.shape)

    @property
    def fs(self) -> float:
        return float(self.meta["cache_fs"])

    @property
    def classes(self) -> List[str]:
        return list(self.meta["classes"])

    @property
    def task_type(self) -> str:
        return str(self.meta["task_type"])

    def load(self, idx: Optional[Sequence[int]] = None) -> np.ndarray:
        if idx is None:
            return np.asarray(self.X, dtype=np.float32)
        idx = np.asarray(idx, dtype=np.int64)
        out = np.empty((len(idx),) + self.X.shape[1:], dtype=np.float32)
        order = np.argsort(idx)
        for pos in order:
            out[pos] = self.X[idx[pos]]
        return out

    def subset_indices(self, max_n: Optional[int] = None, seed: int = 0,
                       stratified: bool = True) -> np.ndarray:
        n = len(self)
        if max_n is None or max_n >= n:
            return np.arange(n)
        rng = np.random.default_rng(seed)
        if not stratified:
            return np.sort(rng.choice(n, size=max_n, replace=False))
        keep: List[np.ndarray] = []
        labels = np.unique(self.y)
        per = max(1, max_n // len(labels))
        for lab in labels:
            idx = np.where(self.y == lab)[0]
            take = min(per, len(idx))
            keep.append(rng.choice(idx, size=take, replace=False))
        out = np.concatenate(keep)
        return np.sort(out)

    def binary_labels(self) -> np.ndarray:
        cfg = self.cfg
        names = self.manifest["class_name"].astype(str).to_numpy()
        out = np.full(len(names), -1, dtype=np.int64)
        out[np.isin(names, cfg.background_classes)] = 0
        out[np.isin(names, cfg.event_classes)] = 1
        return out

    def has_binary_task(self) -> bool:
        b = self.binary_labels()
        return bool((b == 0).any() and (b == 1).any())

    def class_counts(self) -> Dict[str, int]:
        import collections
        c = collections.Counter(self.manifest["class_name"].astype(str))
        return dict(sorted(c.items()))

    def describe(self) -> Dict:
        return dict(
            dataset=self.ds,
            n_windows=len(self),
            window_shape=list(self.X.shape[1:]),
            fs=self.fs,
            classes=self.classes,
            class_counts=self.class_counts(),
            n_groups=int(self.manifest["group_id"].nunique()),
            n_sessions=int(self.manifest["session_id"].nunique()),
            n_locations=int(self.manifest["location_id"].nunique()),
            bytes=int(self.X.nbytes),
        )


def cache_exists(ds: str) -> bool:
    return os.path.exists(os.path.join(C.cache_dir(ds), WINDOWS_NPY))


def available_datasets() -> List[str]:
    return [d for d in C.DATASET_KEYS if cache_exists(d)]
