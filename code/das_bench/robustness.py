from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from . import config as C

EPS = 1e-12


def _rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(x), axis=(-2, -1), keepdims=True)) + EPS


def gaussian_noise(x: np.ndarray, level: float, rng: np.random.Generator,
                   fs: float = 1.0) -> np.ndarray:
    return (x + rng.normal(0.0, 1.0, size=x.shape).astype(np.float32) * level * _rms(x)
            ).astype(np.float32)


def impulsive_noise(x: np.ndarray, level: float, rng: np.random.Generator,
                    fs: float = 1.0) -> np.ndarray:
    mask = rng.random(x.shape) < level
    amp = np.broadcast_to(8.0 * _rms(x), x.shape)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=x.shape)
    return np.where(mask, x + amp * signs, x).astype(np.float32)


def channel_dropout(x: np.ndarray, level: float, rng: np.random.Generator,
                    fs: float = 1.0) -> np.ndarray:
    y = x.copy()
    n, c, _ = x.shape
    k = max(1, int(round(level * c)))
    for i in range(n):
        ch = rng.choice(c, size=min(k, c), replace=False)
        y[i, ch, :] = 0.0
    return y


def channel_mask(x: np.ndarray, level: float, rng: np.random.Generator,
                 fs: float = 1.0) -> np.ndarray:
    y = x.copy()
    n, c, _ = x.shape
    k = max(1, int(round(level * c)))
    for i in range(n):
        s = int(rng.integers(0, max(1, c - k + 1)))
        y[i, s:s + k, :] = 0.0
    return y


def amplitude_scale(x: np.ndarray, level: float, rng: np.random.Generator,
                    fs: float = 1.0) -> np.ndarray:
    n, c, _ = x.shape
    g = 10.0 ** rng.uniform(-level, level, size=(n, c, 1)).astype(np.float32)
    return (x * g).astype(np.float32)


def narrowband_interference(x: np.ndarray, level: float, rng: np.random.Generator,
                            fs: float = 1.0) -> np.ndarray:
    n, c, t = x.shape
    tt = np.arange(t, dtype=np.float32) / max(fs, EPS)
    out = x.copy()
    for i in range(n):
        f0 = float(rng.uniform(0.05, 0.45) * fs)
        phase = rng.uniform(0, 2 * np.pi, size=(c, 1)).astype(np.float32)
        tone = np.sin(2 * np.pi * f0 * tt[None, :] + phase).astype(np.float32)
        out[i] = x[i] + tone * float(level) * float(_rms(x[i:i + 1]))
    return out.astype(np.float32)


CORRUPTION_FUNCS = {
    "gaussian_noise": gaussian_noise,
    "impulsive_noise": impulsive_noise,
    "channel_dropout": channel_dropout,
    "channel_mask": channel_mask,
    "amplitude_scale": amplitude_scale,
    "narrowband_interf": narrowband_interference,
}


def partial_aperture(x: np.ndarray, level: float, rng: np.random.Generator,
                     fs: float = 1.0) -> np.ndarray:
    n, c, _ = x.shape
    keep = max(1, int(round((1.0 - level) * c)))
    y = np.zeros_like(x)
    for i in range(n):
        s = int(rng.integers(0, max(1, c - keep + 1)))
        y[i, s:s + keep, :] = x[i, s:s + keep, :]
    return y


def weak_event(x: np.ndarray, level: float, rng: np.random.Generator,
               fs: float = 1.0) -> np.ndarray:
    return (x * float(1.0 - level)).astype(np.float32)


def truncate_activity(x: np.ndarray, level: float, rng: np.random.Generator,
                      fs: float = 1.0) -> np.ndarray:
    n, _, t = x.shape
    k = max(1, int(round(level * t)))
    y = x.copy()
    for i in range(n):
        if rng.random() < 0.5:
            y[i, :, :k] = 0.0
        else:
            y[i, :, t - k:] = 0.0
    return y


def replay_gain_shift(x: np.ndarray, level: float, rng: np.random.Generator,
                      fs: float = 1.0) -> np.ndarray:
    n = x.shape[0]
    g = (10.0 ** rng.uniform(-level, level, size=(n, 1, 1))).astype(np.float32)
    return (x * g).astype(np.float32)


def vessel_noise(x: np.ndarray, level: float, rng: np.random.Generator,
                 fs: float = 1.0) -> np.ndarray:
    n, c, t = x.shape
    tt = np.arange(t, dtype=np.float32) / max(fs, EPS)
    out = x.copy()
    for i in range(n):
        f0, f1 = 8.0, 30.0
        chirp = np.sin(2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) / max(tt[-1], EPS) * tt ** 2))
        lag = rng.uniform(0, 0.5, size=(c, 1)).astype(np.float32)
        tone = np.sin(2 * np.pi * 12.0 * (tt[None, :] - lag)) * chirp[None, :]
        out[i] = x[i] + tone.astype(np.float32) * float(level) * float(_rms(x[i:i + 1]))
    return out.astype(np.float32)


def environmental_noise(x: np.ndarray, level: float, rng: np.random.Generator,
                        fs: float = 1.0) -> np.ndarray:
    n, c, t = x.shape
    w = rng.normal(0.0, 1.0, size=(n, c, t)).astype(np.float32)
    red = np.cumsum(w, axis=-1)
    red -= red.mean(axis=-1, keepdims=True)
    red /= (red.std(axis=-1, keepdims=True) + EPS)
    return (x + red * float(level) * _rms(x)).astype(np.float32)


DATASET_STRESS = {
    "Xiamen": ("partial_aperture", partial_aperture,
               "Reduced aperture / partial train trajectory"),
    "Utah_2024": ("weak_event", weak_event, "Weak-event attenuation"),
    "Brno": ("truncate_activity", truncate_activity, "Activity truncation"),
    "DAS_10": ("replay_gain_shift", replay_gain_shift, "Replay-amplitude shift"),
    "Fin_Whale": ("vessel_noise", vessel_noise, "Vessel-noise interference"),
    "Brienz": ("environmental_noise", environmental_noise,
               "Increased environmental noise"),
}


def apply(x: np.ndarray, name: str, level: float, fs: float,
          seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if name in CORRUPTION_FUNCS:
        return CORRUPTION_FUNCS[name](np.asarray(x, dtype=np.float32), level, rng, fs)
    for _ds, (nm, fn, _desc) in DATASET_STRESS.items():
        if nm == name:
            return fn(np.asarray(x, dtype=np.float32), level, rng, fs)
    raise KeyError("Unknown corruption %r" % name)


def corruption_plan(ds: str) -> Dict[str, Dict]:
    plan = {k: dict(v) for k, v in C.CORRUPTIONS.items()}
    if ds in DATASET_STRESS:
        nm, _fn, desc = DATASET_STRESS[ds]
        plan[nm] = dict(levels=[0.1, 0.3, 0.6], unit=desc, dataset_specific=True)
    if ds == "Xiamen":
        for k in ("channel_dropout", "channel_mask", "partial_aperture"):
            plan.pop(k, None)
    return plan


def level_name(i: int) -> str:
    return C.CORRUPTION_LEVEL_NAMES[min(i, len(C.CORRUPTION_LEVEL_NAMES) - 1)]
