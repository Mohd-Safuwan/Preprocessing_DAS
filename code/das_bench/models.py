from __future__ import annotations

import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from . import config as C

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


def device() -> "torch.device":
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is not available")
    if C.DEVICE == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    if _HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


if _HAS_TORCH:

    class Compact1DCNN(nn.Module):
        def __init__(self, in_ch: int, n_classes: int, width: int = 32):
            super().__init__()
            w = width
            self.net = nn.Sequential(
                nn.Conv1d(in_ch, w, 7, padding=3), nn.BatchNorm1d(w), nn.ReLU(),
                nn.MaxPool1d(4),
                nn.Conv1d(w, w * 2, 5, padding=2), nn.BatchNorm1d(w * 2), nn.ReLU(),
                nn.MaxPool1d(4),
                nn.Conv1d(w * 2, w * 4, 3, padding=1), nn.BatchNorm1d(w * 4), nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(w * 4, w * 4, 3, padding=1), nn.BatchNorm1d(w * 4), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                      nn.Linear(w * 4, n_classes))

        def forward(self, x):
            return self.head(self.net(x))

    class Compact2DCNN(nn.Module):
        def __init__(self, in_ch: int, n_classes: int, width: int = 16):
            super().__init__()
            w = width
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(w, w * 2, 3, padding=1), nn.BatchNorm2d(w * 2), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(w * 2, w * 4, 3, padding=1), nn.BatchNorm2d(w * 4), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(w * 4, w * 8, 3, padding=1), nn.BatchNorm2d(w * 8), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                      nn.Linear(w * 8, n_classes))

        def forward(self, x):
            return self.head(self.net(x))

    class _FastSigmoidSpike(torch.autograd.Function):
        slope = 25.0

        @staticmethod
        def forward(ctx, v):
            ctx.save_for_backward(v)
            return (v > 0).float()

        @staticmethod
        def backward(ctx, grad_out):
            (v,) = ctx.saved_tensors
            sg = 1.0 / (_FastSigmoidSpike.slope * v.abs() + 1.0) ** 2
            return grad_out * sg

    spike_fn = _FastSigmoidSpike.apply

    class LIFCell(nn.Module):
        def __init__(self, beta: float = 0.9, threshold: float = 1.0):
            super().__init__()
            self.beta = beta
            self.threshold = threshold

        def forward(self, cur, mem):
            mem = self.beta * mem + cur
            spk = spike_fn(mem - self.threshold)
            mem = mem - spk * self.threshold
            return spk, mem

    class CompactSNN(nn.Module):
        def __init__(self, in_ch: int, n_classes: int, width: int = 16,
                     n_steps: int = 16, beta: float = 0.9):
            super().__init__()
            self.n_steps = n_steps
            w = width
            self.c1 = nn.Conv2d(in_ch, w, 3, padding=1, stride=2)
            self.c2 = nn.Conv2d(w, w * 2, 3, padding=1, stride=2)
            self.c3 = nn.Conv2d(w * 2, w * 4, 3, padding=1, stride=2)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(w * 4, n_classes)
            self.l1, self.l2, self.l3 = LIFCell(beta), LIFCell(beta), LIFCell(beta)
            self.lout = LIFCell(beta)
            self.spike_count = 0.0

        def forward(self, x):
            b = x.shape[0]
            m1 = m2 = m3 = mo = None
            out = 0.0
            total_spikes = 0.0
            for _ in range(self.n_steps):
                c = self.c1(x)
                if m1 is None:
                    m1 = torch.zeros_like(c)
                s1, m1 = self.l1(c, m1)
                c = self.c2(s1)
                if m2 is None:
                    m2 = torch.zeros_like(c)
                s2, m2 = self.l2(c, m2)
                c = self.c3(s2)
                if m3 is None:
                    m3 = torch.zeros_like(c)
                s3, m3 = self.l3(c, m3)
                z = self.fc(self.pool(s3).flatten(1))
                if mo is None:
                    mo = torch.zeros_like(z)
                so, mo = self.lout(z, mo)
                out = out + so
                total_spikes = total_spikes + (s1.sum() + s2.sum() + s3.sum()).detach()
            self.spike_count = float(total_spikes) / max(b, 1)
            return out + mo * 1e-3


def count_parameters(model) -> int:
    if not _HAS_TORCH or not isinstance(model, nn.Module):
        return 0
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build(name: str, input_shape: Tuple[int, ...], n_classes: int):
    if name == "cnn1d":
        return Compact1DCNN(input_shape[0], n_classes)
    if name == "cnn2d":
        return Compact2DCNN(input_shape[0], n_classes)
    if name == "snn":
        return CompactSNN(input_shape[0], n_classes)
    if name == "tree":
        return build_tree(n_classes)
    raise KeyError("Unknown model %r" % name)


def build_tree(n_classes: int, seed: int = 0):
    try:
        import xgboost as xgb
        return xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
            objective="binary:logistic" if n_classes == 2 else "multi:softprob",
            tree_method="hist", eval_metric="logloss", n_jobs=-1)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.1,
            early_stopping=True, validation_fraction=0.15,
            random_state=seed)


def tree_backend() -> str:
    try:
        import xgboost
        return "xgboost"
    except Exception:
        return "sklearn_histgb"


def tree_features(X: np.ndarray, max_dims: int = 2048) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    flat = X.reshape(n, -1)
    d = flat.shape[1]
    if d <= max_dims:
        return flat
    if X.ndim == 4:
        from .represent import resize2d
        h = int(np.sqrt(max_dims / 2))
        w = max_dims // max(h, 1)
        small = resize2d(X[:, 0], (h, w))
        return small.reshape(n, -1)
    k = int(np.ceil(d / max_dims))
    pad = (-d) % k
    if pad:
        flat = np.pad(flat, ((0, 0), (0, pad)), mode="edge")
    return flat.reshape(n, -1, k).mean(axis=2)


def _class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(np.asarray(y, dtype=int), minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return w.astype(np.float32)


def train_torch(model, Xtr, ytr, Xva, yva, n_classes: int, seed: int = 0,
                epochs: Optional[int] = None, batch_size: Optional[int] = None,
                lr: Optional[float] = None, patience: Optional[int] = None,
                verbose: bool = False, max_minutes: Optional[float] = None) -> Dict:
    set_seed(seed)
    dev = device()
    cfg = C.TRAIN
    epochs = epochs or cfg["epochs"]
    batch_size = batch_size or cfg["batch_size"]
    lr = lr or cfg["lr"]
    patience = patience if patience is not None else cfg["patience"]
    max_minutes = max_minutes or cfg["max_train_minutes"]

    model = model.to(dev)
    w = torch.tensor(_class_weights(ytr, n_classes), device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    tr_x = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    tr_y = torch.from_numpy(np.ascontiguousarray(ytr, dtype=np.int64))
    va_x = torch.from_numpy(np.ascontiguousarray(Xva, dtype=np.float32))
    va_y = torch.from_numpy(np.ascontiguousarray(yva, dtype=np.int64))
    n = len(tr_x)

    use_amp = bool(cfg["amp"]) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = {"loss": np.inf, "state": None, "epoch": -1}
    hist = []
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        run = 0.0
        for s in range(0, n, batch_size):
            b = perm[s:s + batch_size]
            xb = tr_x[b].to(dev, non_blocking=True)
            yb = tr_y[b].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            run += float(loss) * len(b)
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for s in range(0, len(va_x), batch_size):
                xb = va_x[s:s + batch_size].to(dev)
                yb = va_y[s:s + batch_size].to(dev)
                vl += float(crit(model(xb), yb)) * len(xb)
        vl /= max(len(va_x), 1)
        hist.append(dict(epoch=ep, train_loss=run / max(n, 1), val_loss=vl))
        if verbose:
            print("   epoch %2d  train %.4f  val %.4f" % (ep, run / max(n, 1), vl))

        if vl < best["loss"] - 1e-5:
            best = {"loss": vl, "epoch": ep,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        elif patience and ep - best["epoch"] >= patience:
            break
        if (time.perf_counter() - t0) / 60.0 > max_minutes:
            if verbose:
                print("   stopped on the wall-clock guard (%.1f min)" % max_minutes)
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return dict(model=model, history=hist, best_epoch=best["epoch"],
                best_val_loss=float(best["loss"]),
                train_seconds=time.perf_counter() - t0,
                n_parameters=count_parameters(model))


def predict_torch(model, X, batch_size: int = 128) -> Tuple[np.ndarray, float, float]:
    dev = device()
    model = model.to(dev).eval()
    xs = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    out = []
    spikes = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(xs), batch_size):
            xb = xs[s:s + batch_size].to(dev)
            logits = model(xb)
            out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            if hasattr(model, "spike_count"):
                spikes.append(model.spike_count)
    dt = time.perf_counter() - t0
    proba = np.concatenate(out, axis=0) if out else np.empty((0, 2))
    return proba, dt, float(np.mean(spikes)) if spikes else float("nan")


def train_tree(Xtr, ytr, Xva, yva, n_classes: int, seed: int = 0) -> Dict:
    from sklearn.utils.class_weight import compute_sample_weight
    clf = build_tree(n_classes, seed=seed)
    ftr = tree_features(Xtr)
    sw = compute_sample_weight("balanced", ytr)
    t0 = time.perf_counter()
    try:
        clf.fit(ftr, ytr, sample_weight=sw)
    except TypeError:
        clf.fit(ftr, ytr)
    return dict(model=clf, train_seconds=time.perf_counter() - t0,
                n_parameters=int(getattr(clf, "n_estimators", 0)),
                backend=tree_backend(), history=[])


def predict_tree(clf, X) -> Tuple[np.ndarray, float, float]:
    f = tree_features(X)
    t0 = time.perf_counter()
    proba = clf.predict_proba(f)
    return np.asarray(proba, dtype=np.float64), time.perf_counter() - t0, float("nan")


def fit_predict(name: str, Xtr, ytr, Xva, yva, Xte, yte, n_classes: int,
                seed: int = 0, verbose: bool = False, **kw) -> Dict:
    set_seed(seed)
    if name == "tree":
        info = train_tree(Xtr, ytr, Xva, yva, n_classes, seed=seed)
        pv, tv, _ = predict_tree(info["model"], Xva)
        pt, tt, _ = predict_tree(info["model"], Xte)
        spikes = float("nan")
    else:
        model = build(name, Xtr.shape[1:], n_classes)
        info = train_torch(model, Xtr, ytr, Xva, yva, n_classes, seed=seed,
                           verbose=verbose, **kw)
        pv, tv, _ = predict_torch(info["model"], Xva)
        pt, tt, spikes = predict_torch(info["model"], Xte)
    return dict(
        proba_val=pv, proba_test=pt,
        train_seconds=info["train_seconds"],
        infer_seconds_per_sample=tt / max(len(Xte), 1),
        n_parameters=info.get("n_parameters", 0),
        best_epoch=info.get("best_epoch", -1),
        history=info.get("history", []),
        spikes_per_sample=spikes,
        backend=info.get("backend", "torch"),
        model=info["model"],
    )


def model_input_ok(model_name: str, representation: str) -> bool:
    if model_name == "cnn1d":
        return representation == "R1"
    if model_name in ("cnn2d", "snn"):
        return representation in ("R2", "R3", "R4")
    return True
