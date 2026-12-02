from __future__ import annotations

import os
import platform
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import config as C


def environment() -> Dict[str, str]:
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": str(os.cpu_count()),
    }
    try:
        import psutil
        info["ram_gb"] = "%.1f" % (psutil.virtual_memory().total / 1e9)
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gb"] = "%.1f" % (
                torch.cuda.get_device_properties(0).total_memory / 1e9)
    except Exception:
        pass
    for mod in ("numpy", "scipy", "sklearn", "pywt", "pandas"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = "missing"
    try:
        import xgboost
        info["xgboost"] = xgboost.__version__
    except Exception:
        info["xgboost"] = "missing (HistGradientBoosting used instead)"
    return info


class Timer:
    def __init__(self, track_memory: bool = True):
        self.track_memory = track_memory
        self.seconds = 0.0
        self.peak_mb = float("nan")

    def __enter__(self):
        self._t0 = time.perf_counter()
        if self.track_memory:
            try:
                import tracemalloc
                tracemalloc.start()
                self._trace = True
            except Exception:
                self._trace = False
        else:
            self._trace = False
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        if self._trace:
            import tracemalloc
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.peak_mb = peak / 1e6
        return False


def time_callable(fn: Callable, *args, repeat: int = 3, warmup: int = 1, **kw):
    for _ in range(warmup):
        fn(*args, **kw)
    times = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*args, **kw)
        times.append(time.perf_counter() - t0)
    return dict(median_s=float(np.median(times)), min_s=float(np.min(times)),
                max_s=float(np.max(times)), n=repeat), out


def gpu_memory_mb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / 1e6)
    except Exception:
        pass
    return float("nan")


def reset_gpu_memory() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
    except Exception:
        pass


def storage_estimate(shape: Sequence[int], dtype=np.float32) -> Dict[str, float]:
    n = int(np.prod(shape))
    b = n * np.dtype(dtype).itemsize
    return dict(bytes=float(b), mb=b / 1e6, gb=b / 1e9)


def hours_of_das_equivalent(ds: str, seconds_per_window: float) -> float:
    cfg = C.get(ds)
    windows_per_hour = 3600.0 / max(cfg.hop_sec, 1e-9)
    return float(seconds_per_window * windows_per_hour)


def efficiency_row(ds: str, label: str, preprocess_s: float, represent_s: float,
                   n_windows: int, feature_shape: Sequence[int],
                   train_s: float = np.nan, infer_s_per_sample: float = np.nan,
                   n_parameters: int = 0, cpu_peak_mb: float = np.nan,
                   gpu_peak_mb: float = np.nan,
                   spikes_per_sample: float = np.nan) -> Dict:
    per_window_pp = preprocess_s / max(n_windows, 1)
    per_window_rep = represent_s / max(n_windows, 1)
    st = storage_estimate((n_windows,) + tuple(feature_shape))
    return dict(
        dataset=ds, label=label,
        preprocess_s_total=preprocess_s,
        preprocess_s_per_window=per_window_pp,
        represent_s_total=represent_s,
        represent_s_per_window=per_window_rep,
        pipeline_s_per_window=per_window_pp + per_window_rep,
        s_per_hour_of_das=hours_of_das_equivalent(ds, per_window_pp + per_window_rep),
        train_s=train_s,
        infer_s_per_sample=infer_s_per_sample,
        n_parameters=n_parameters,
        cpu_peak_mb=cpu_peak_mb,
        gpu_peak_mb=gpu_peak_mb,
        feature_shape=str(tuple(feature_shape)),
        feature_storage_mb=st["mb"],
        spikes_per_sample=spikes_per_sample,
    )
