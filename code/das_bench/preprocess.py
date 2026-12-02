from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from . import config as C

EPS = 1e-12


def _sos_bandpass(fs: float, band: Tuple[float, float], order: int = 4):
    from scipy.signal import butter
    nyq = fs / 2.0
    lo = max(band[0], 1e-6) / nyq
    hi = min(band[1], nyq * 0.98) / nyq
    if hi <= lo:
        return butter(order, lo, btype="highpass", output="sos")
    if lo <= 1e-6:
        return butter(order, hi, btype="lowpass", output="sos")
    return butter(order, [lo, hi], btype="bandpass", output="sos")


def bandpass(x: np.ndarray, fs: float, band: Tuple[float, float],
             order: int = 4) -> np.ndarray:
    from scipy.signal import sosfiltfilt
    sos = _sos_bandpass(fs, band, order)
    pad = min(3 * (sos.shape[0] * 2), x.shape[-1] - 1)
    y = sosfiltfilt(sos, x, axis=-1, padlen=max(0, pad))
    return np.ascontiguousarray(y, dtype=np.float32)


def median_despike(x: np.ndarray, fs: float, kernel_ms: float = 5.0,
                   n_mad: float = 5.0) -> np.ndarray:
    from scipy.ndimage import median_filter
    k = int(max(3, round(kernel_ms * 1e-3 * fs)))
    if k % 2 == 0:
        k += 1
    k = min(k, max(3, x.shape[-1] // 2 * 2 - 1))
    med = median_filter(x, size=(1,) * (x.ndim - 1) + (k,), mode="nearest")
    resid = x - med
    mad = np.median(np.abs(resid - np.median(resid, axis=-1, keepdims=True)),
                    axis=-1, keepdims=True)
    thr = n_mad * 1.4826 * mad + EPS
    out = np.where(np.abs(resid) > thr, med, x)
    return np.ascontiguousarray(out, dtype=np.float32)


def wavelet_denoise(x: np.ndarray, wavelet: str = "db4", level: int = 4,
                    mode: str = "soft") -> np.ndarray:
    import pywt
    n = x.shape[-1]
    max_level = pywt.dwt_max_level(n, pywt.Wavelet(wavelet).dec_len)
    lv = int(max(1, min(level, max_level)))
    coeffs = pywt.wavedec(x, wavelet, level=lv, axis=-1)
    detail1 = coeffs[-1]
    sigma = np.median(np.abs(detail1 - np.median(detail1, axis=-1, keepdims=True)),
                      axis=-1, keepdims=True) / 0.6745
    thr = sigma * np.sqrt(2.0 * np.log(max(n, 2)))
    out = [coeffs[0]] + [np.where(c == 0, c, pywt.threshold(c, thr, mode=mode))
                         for c in coeffs[1:]]
    y = pywt.waverec(out, wavelet, axis=-1)
    if y.shape[-1] > n:
        y = y[..., :n]
    elif y.shape[-1] < n:
        pad = [(0, 0)] * (y.ndim - 1) + [(0, n - y.shape[-1])]
        y = np.pad(y, pad, mode="edge")
    return np.ascontiguousarray(y, dtype=np.float32)


def apply_filter(x: np.ndarray, code: str, cfg: "C.DatasetConfig",
                 fs: Optional[float] = None) -> np.ndarray:
    fs = fs if fs is not None else cfg.cache_fs
    x = np.asarray(x, dtype=np.float32)
    if code == "F0":
        return x
    if code == "F1":
        return bandpass(x, fs, cfg.bandpass)
    if code == "F2":
        return median_despike(x, fs, cfg.median_kernel_ms)
    if code == "F3":
        return wavelet_denoise(x, cfg.wavelet, cfg.wavelet_level)
    if code == "F4":
        return wavelet_denoise(bandpass(x, fs, cfg.bandpass), cfg.wavelet, cfg.wavelet_level)
    raise KeyError("Unknown filter code %r" % code)


class Normalizer:
    def __init__(self, code: str):
        if code not in C.NORMALIZERS:
            raise KeyError("Unknown normalization code %r" % code)
        self.code = code
        self.stats: Dict[str, float] = {}
        self._fitted = False

    def fit(self, chunks) -> "Normalizer":
        if self.code == "N1":
            n = 0
            s1 = 0.0
            s2 = 0.0
            for blk in chunks:
                b = np.asarray(blk, dtype=np.float64)
                n += b.size
                s1 += b.sum()
                s2 += np.square(b).sum()
            mean = s1 / max(n, 1)
            var = max(s2 / max(n, 1) - mean ** 2, 0.0)
            self.stats = dict(mean=float(mean), std=float(np.sqrt(var) + EPS))
        self._fitted = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Normalizer.fit must be called before transform")
        x = np.asarray(x, dtype=np.float32)
        c = self.code
        if c == "N0":
            return x
        if c == "N1":
            return ((x - self.stats["mean"]) / self.stats["std"]).astype(np.float32)
        if c == "N2":
            m = x.mean(axis=(-2, -1), keepdims=True)
            s = x.std(axis=(-2, -1), keepdims=True) + EPS
            return ((x - m) / s).astype(np.float32)
        if c == "N3":
            m = x.mean(axis=-1, keepdims=True)
            s = x.std(axis=-1, keepdims=True) + EPS
            return ((x - m) / s).astype(np.float32)
        if c == "N4":
            med = np.median(x, axis=(-2, -1), keepdims=True)
            mad = np.median(np.abs(x - med), axis=(-2, -1), keepdims=True)
            return ((x - med) / (1.4826 * mad + EPS)).astype(np.float32)
        if c == "N5":
            lo = x.min(axis=(-2, -1), keepdims=True)
            hi = x.max(axis=(-2, -1), keepdims=True)
            return ((x - lo) / (hi - lo + EPS)).astype(np.float32)
        raise KeyError(c)

    def describe(self) -> Dict:
        return dict(code=self.code, name=C.NORMALIZERS[self.code], stats=dict(self.stats))


def is_degenerate(ds: str, norm_code: str) -> bool:
    cfg = C.get(ds)
    return (not cfg.spatial) and norm_code == "N3"
