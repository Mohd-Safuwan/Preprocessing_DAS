from __future__ import annotations

from typing import Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from .preprocess import Normalizer, apply_filter

EPS = 1e-12

R1_MAX_CHANNELS = 32
R1_MAX_SAMPLES = 1024


def resize2d(img: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    from scipy.ndimage import zoom, uniform_filter
    h, w = img.shape[-2], img.shape[-1]
    H, W = shape
    if (h, w) == (H, W):
        return np.ascontiguousarray(img, dtype=np.float32)
    out = img
    fh, fw = h / H, w / W
    if fh > 1.0 or fw > 1.0:
        size = [1] * (img.ndim - 2) + [max(1, int(fh)), max(1, int(fw))]
        out = uniform_filter(out, size=size, mode="nearest")
    factors = [1.0] * (img.ndim - 2) + [H / h, W / w]
    out = zoom(out, factors, order=1, mode="nearest", grid_mode=False)
    out = out[..., :H, :W]
    if out.shape[-2] != H or out.shape[-1] != W:
        pad = [(0, 0)] * (out.ndim - 2) + [(0, H - out.shape[-2]), (0, W - out.shape[-1])]
        out = np.pad(out, pad, mode="edge")
    return np.ascontiguousarray(out, dtype=np.float32)


def _stack_trace(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=-2) if x.ndim == 3 else x


def _stft_params(n: int) -> Tuple[int, int]:
    nper = 1 << int(np.floor(np.log2(max(16, n // 8))))
    nper = int(np.clip(nper, 16, 512))
    return nper, nper * 3 // 4


def rep_r1(x: np.ndarray, cfg: "C.DatasetConfig") -> np.ndarray:
    n, c, t = x.shape
    nc = min(c, R1_MAX_CHANNELS)
    ch = np.unique(np.linspace(0, c - 1, nc).astype(np.int64))
    y = x[:, ch, :]
    if t > R1_MAX_SAMPLES:
        from scipy.signal import resample_poly
        from fractions import Fraction
        fr = Fraction(R1_MAX_SAMPLES, t).limit_denominator(512)
        y = resample_poly(y, fr.numerator, fr.denominator, axis=-1)
        y = y[..., :R1_MAX_SAMPLES]
        if y.shape[-1] < R1_MAX_SAMPLES:
            y = np.pad(y, ((0, 0), (0, 0), (0, R1_MAX_SAMPLES - y.shape[-1])), mode="edge")
    return np.ascontiguousarray(y, dtype=np.float32)


def rep_r2(x: np.ndarray, cfg: "C.DatasetConfig") -> np.ndarray:
    H, W = cfg.image_shape
    if cfg.spatial and x.shape[1] > 1:
        img = x
    else:
        n, _, t = x.shape
        frame = max(8, t // H)
        n_fr = max(1, t // frame)
        img = x[:, 0, :n_fr * frame].reshape(n, n_fr, frame)
    return resize2d(img, (H, W))[:, None, :, :]


def rep_r3(x: np.ndarray, cfg: "C.DatasetConfig", fs: Optional[float] = None) -> np.ndarray:
    from scipy.signal import stft
    fs = fs if fs is not None else cfg.cache_fs
    H, W = cfg.image_shape
    tr = _stack_trace(x)
    nper, nover = _stft_params(tr.shape[-1])
    _, _, Z = stft(tr, fs=fs, nperseg=nper, noverlap=nover, axis=-1,
                   boundary=None, padded=True)
    S = np.log10(np.abs(Z) + EPS).astype(np.float32)
    return resize2d(S, (H, W))[:, None, :, :]


def rep_r4(x: np.ndarray, cfg: "C.DatasetConfig", fs: Optional[float] = None,
           n_scales: int = 64, sub_chunk: int = 32) -> np.ndarray:
    import pywt
    fs = fs if fs is not None else cfg.cache_fs
    H, W = cfg.image_shape
    tr = _stack_trace(x)
    wavelet = "cmor1.5-1.0"
    fc = pywt.central_frequency(wavelet)
    f_lo = max(cfg.bandpass[0] * 0.5, fs / tr.shape[-1] * 2)
    f_hi = min(cfg.bandpass[1] * 1.5, fs * 0.45)
    if f_hi <= f_lo:
        f_lo, f_hi = fs / tr.shape[-1] * 2, fs * 0.45
    freqs = np.geomspace(f_lo, f_hi, n_scales)
    scales = fc * fs / freqs

    out = np.empty((len(tr), H, W), dtype=np.float32)
    for s in range(0, len(tr), sub_chunk):
        blk = tr[s:s + sub_chunk]
        coef, _ = pywt.cwt(blk, scales, wavelet, sampling_period=1.0 / fs,
                           axis=-1, method="fft")
        S = np.log10(np.abs(coef) + EPS).astype(np.float32)
        out[s:s + sub_chunk] = resize2d(np.moveaxis(S, 0, 1), (H, W))
        del coef, S
    return out[:, None, :, :]


_REPS = {"R1": rep_r1, "R2": rep_r2, "R3": rep_r3, "R4": rep_r4}


def apply_representation(x: np.ndarray, code: str, cfg: "C.DatasetConfig",
                         fs: Optional[float] = None) -> np.ndarray:
    if code not in _REPS:
        raise KeyError("Unknown representation code %r" % code)
    if code in ("R3", "R4"):
        return _REPS[code](x, cfg, fs)
    return _REPS[code](x, cfg)


def representation_note(ds: str, code: str) -> str:
    cfg = C.get(ds)
    if code == "R2" and not cfg.spatial:
        return "frame-stacked pseudo-image (dataset has a single channel)"
    return ""


class Pipeline:
    def __init__(self, ds: str, filter_code: str, norm_code: str,
                 representation: str = "R2", chunk: int = 128):
        self.ds = ds
        self.cfg = C.get(ds)
        self.filter_code = filter_code
        self.norm_code = norm_code
        self.representation = representation
        self.chunk = chunk
        self.norm = Normalizer(norm_code)
        self._fitted = False

    @property
    def code(self) -> str:
        return "%s|%s" % (self.filter_code, self.norm_code)

    @property
    def full_code(self) -> str:
        return "%s|%s|%s" % (self.filter_code, self.norm_code, self.representation)

    def __repr__(self) -> str:
        return "Pipeline(%s, %s)" % (self.ds, self.full_code)

    def _iter_filtered(self, store, idx: Sequence[int]) -> Iterator[np.ndarray]:
        idx = np.asarray(idx, dtype=np.int64)
        for s in range(0, len(idx), self.chunk):
            blk = store.load(idx[s:s + self.chunk])
            yield apply_filter(blk, self.filter_code, self.cfg, store.fs)

    def fit(self, store, train_idx: Sequence[int]) -> "Pipeline":
        self.norm.fit(self._iter_filtered(store, train_idx))
        self._fitted = True
        return self

    def transform(self, store, idx: Sequence[int]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Pipeline.fit must be called before transform")
        out = []
        for blk in self._iter_filtered(store, idx):
            z = self.norm.transform(blk)
            out.append(apply_representation(z, self.representation, self.cfg, store.fs))
        return np.concatenate(out, axis=0) if out else np.empty((0,))

    def fit_transform(self, store, train_idx: Sequence[int],
                      other_idx: Optional[Sequence[int]] = None):
        self.fit(store, train_idx)
        Xtr = self.transform(store, train_idx)
        if other_idx is None:
            return Xtr
        return Xtr, self.transform(store, other_idx)

    def transform_array(self, x: np.ndarray, fs: float) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Pipeline.fit must be called before transform_array")
        out = []
        for s in range(0, len(x), self.chunk):
            blk = apply_filter(x[s:s + self.chunk], self.filter_code, self.cfg, fs)
            z = self.norm.transform(blk)
            out.append(apply_representation(z, self.representation, self.cfg, fs))
        return np.concatenate(out, axis=0) if out else np.empty((0,))

    def describe(self) -> dict:
        return dict(dataset=self.ds, filter=self.filter_code,
                    filter_name=C.FILTERS[self.filter_code],
                    norm=self.norm_code, norm_name=C.NORMALIZERS[self.norm_code],
                    representation=self.representation,
                    representation_name=C.REPRESENTATIONS[self.representation],
                    note=representation_note(self.ds, self.representation),
                    **{"norm_" + k: v for k, v in self.norm.stats.items()})
