from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-12


def _match_scale(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    num = np.sum(ref * x, axis=(-2, -1), keepdims=True)
    den = np.sum(x * x, axis=(-2, -1), keepdims=True) + EPS
    return x * (num / den)


def waveform_correlation(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    a = ref.reshape(len(ref), -1)
    b = x.reshape(len(x), -1)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = np.sum(a * b, axis=1)
    den = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1)) + EPS
    return num / den


def signal_to_distortion(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    xs = _match_scale(ref, x)
    num = np.sum(ref ** 2, axis=(-2, -1))
    den = np.sum((ref - xs) ** 2, axis=(-2, -1)) + EPS
    return 10.0 * np.log10(num / den + EPS)


def peak_amplitude_distortion(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    xs = _match_scale(ref, x)
    pa = np.max(np.abs(ref), axis=(-2, -1))
    pb = np.max(np.abs(xs), axis=(-2, -1))
    return (pb - pa) / (pa + EPS)


def _envelope(x: np.ndarray) -> np.ndarray:
    from scipy.signal import hilbert
    stack = x.mean(axis=-2)
    env = np.abs(hilbert(stack, axis=-1))
    return env


def onset_index(x: np.ndarray, frac: float = 0.2) -> np.ndarray:
    env = _envelope(x)
    thr = frac * env.max(axis=-1, keepdims=True)
    above = env >= thr
    idx = np.argmax(above, axis=-1)
    idx = np.where(above.any(axis=-1), idx, -1)
    return idx


def onset_shift(ref: np.ndarray, x: np.ndarray, fs: float) -> np.ndarray:
    a, b = onset_index(ref), onset_index(x)
    shift = (b - a).astype(np.float64)
    shift[(a < 0) | (b < 0)] = np.nan
    return shift / fs * 1000.0


def event_duration(x: np.ndarray, fs: float, frac: float = 0.2) -> np.ndarray:
    env = _envelope(x)
    thr = frac * env.max(axis=-1, keepdims=True)
    return (env >= thr).sum(axis=-1) / fs


def duration_change(ref: np.ndarray, x: np.ndarray, fs: float) -> np.ndarray:
    da, db = event_duration(ref, fs), event_duration(x, fs)
    return (db - da) / (da + EPS)


def _psd(x: np.ndarray, fs: float, nperseg: Optional[int] = None):
    from scipy.signal import welch
    n = x.shape[-1]
    nper = nperseg or int(min(256, max(16, 2 ** int(np.log2(max(n // 4, 16))))))
    f, p = welch(x, fs=fs, nperseg=min(nper, n), axis=-1)
    return f, p.mean(axis=-2) if p.ndim == 3 else p


def spectral_energy_preservation(ref: np.ndarray, x: np.ndarray, fs: float,
                                 band: Optional[Tuple[float, float]] = None) -> np.ndarray:
    f, pa = _psd(ref, fs)
    _, pb = _psd(x, fs)
    if band is None:
        m = np.ones_like(f, dtype=bool)
    else:
        m = (f >= band[0]) & (f <= band[1])
    ea = pa[..., m].sum(axis=-1)
    eb = pb[..., m].sum(axis=-1)
    return eb / (ea + EPS)


def spectral_convergence(ref: np.ndarray, x: np.ndarray, fs: float) -> np.ndarray:
    _, pa = _psd(ref, fs)
    _, pb = _psd(x, fs)
    num = np.sqrt(np.sum((pa - pb) ** 2, axis=-1))
    den = np.sqrt(np.sum(pa ** 2, axis=-1)) + EPS
    return num / den


def snr_improvement(ref: np.ndarray, x: np.ndarray, fs: float,
                    band: Tuple[float, float]) -> np.ndarray:
    def _snr(a):
        f, p = _psd(a, fs)
        m = (f >= band[0]) & (f <= band[1])
        sig = p[..., m].sum(axis=-1)
        noi = p[..., ~m].sum(axis=-1) + EPS
        return 10.0 * np.log10(sig / noi + EPS)
    return _snr(x) - _snr(ref)


def spatial_coherence(x: np.ndarray) -> np.ndarray:
    if x.shape[-2] < 2:
        return np.full(len(x), np.nan)
    a = x[:, :-1, :]
    b = x[:, 1:, :]
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    num = np.sum(a * b, axis=-1)
    den = np.sqrt(np.sum(a * a, axis=-1) * np.sum(b * b, axis=-1)) + EPS
    return np.nanmean(num / den, axis=-1)


def coherence_preservation(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    ca, cb = spatial_coherence(ref), spatial_coherence(x)
    return cb - ca


def compute_all(ref: np.ndarray, x: np.ndarray, fs: float,
                band: Tuple[float, float]) -> Dict[str, float]:
    ref = np.asarray(ref, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    out = {
        "waveform_corr": waveform_correlation(ref, x),
        "sdr_db": signal_to_distortion(ref, x),
        "peak_distortion": peak_amplitude_distortion(ref, x),
        "onset_shift_ms": onset_shift(ref, x, fs),
        "duration_change": duration_change(ref, x, fs),
        "spectral_energy_ratio": spectral_energy_preservation(ref, x, fs, band),
        "spectral_convergence": spectral_convergence(ref, x, fs),
        "snr_improvement_db": snr_improvement(ref, x, fs, band),
        "spatial_coherence_change": coherence_preservation(ref, x),
    }
    agg: Dict[str, float] = {}
    for k, v in out.items():
        v = np.asarray(v, dtype=np.float64)
        agg[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        agg[k + "_std"] = float(np.nanstd(v)) if np.isfinite(v).any() else float("nan")
    agg["spatial_coherence_ref"] = float(np.nanmean(spatial_coherence(ref)))
    agg["spatial_coherence_filtered"] = float(np.nanmean(spatial_coherence(x)))
    return agg


def overprocessing_flag(row: Dict[str, float],
                        corr_min: float = 0.5,
                        onset_max_ms: float = 50.0,
                        energy_lo: float = 0.5,
                        energy_hi: float = 2.0) -> bool:
    corr = row.get("waveform_corr", np.nan)
    onset = abs(row.get("onset_shift_ms", 0.0) or 0.0)
    energy = row.get("spectral_energy_ratio", 1.0)
    return bool((np.isfinite(corr) and corr < corr_min)
                or (np.isfinite(onset) and onset > onset_max_ms)
                or (np.isfinite(energy) and not (energy_lo <= energy <= energy_hi)))
