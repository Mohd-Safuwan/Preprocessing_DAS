from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C

Split = Dict[str, np.ndarray]


def _group_table(groups: Sequence[str], y: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = np.asarray(groups)
    y = np.asarray(y, dtype=int)
    uniq, inv = np.unique(g, return_inverse=True)
    sizes = np.bincount(inv, minlength=len(uniq))
    n_cls = int(y.max()) + 1
    counts = np.zeros((len(uniq), n_cls), dtype=np.int64)
    np.add.at(counts, (inv, y), 1)
    dom = counts.argmax(axis=1)
    return uniq, sizes, dom


def group_aware_split(y: Sequence[int], groups: Sequence[str],
                      ratios: Tuple[float, float, float],
                      seed: int = 0) -> Split:
    y = np.asarray(y, dtype=int)
    uniq, sizes, dom = _group_table(groups, y)
    rng = np.random.default_rng(seed)
    names = ["train", "val", "test"]
    assign: Dict[int, str] = {}

    for cls in np.unique(dom):
        gi = np.where(dom == cls)[0]
        rng.shuffle(gi)
        total = sizes[gi].sum()
        quota = {n: r * total for n, r in zip(names, ratios) if r > 0}
        filled = {n: 0.0 for n in quota}
        for g in gi[np.argsort(-sizes[gi], kind="stable")]:
            if not quota:
                assign[int(g)] = "train"
                continue
            shortfall = {n: (quota[n] - filled[n]) / quota[n] for n in quota}
            target = max(shortfall, key=shortfall.get)
            assign[int(g)] = target
            filled[target] += sizes[g]

    gmap = {u: assign.get(i, "train") for i, u in enumerate(uniq)}
    g = np.asarray(groups)
    out = {n: np.where(np.array([gmap[v] for v in g]) == n)[0] for n in names}
    return _guard(out, y)


def random_split(y: Sequence[int], ratios: Tuple[float, float, float],
                 seed: int = 0) -> Split:
    from sklearn.model_selection import train_test_split
    y = np.asarray(y, dtype=int)
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, train_size=ratios[0], random_state=seed,
                                stratify=y)
    rel = ratios[1] / max(ratios[1] + ratios[2], 1e-9)
    va, te = train_test_split(rest, train_size=rel, random_state=seed,
                              stratify=y[rest])
    return _guard(dict(train=np.sort(tr), val=np.sort(va), test=np.sort(te)), y)


def temporal_split(y: Sequence[int], t: Sequence[float], groups: Sequence[str],
                   ratios: Tuple[float, float, float]) -> Split:
    y = np.asarray(y, dtype=int)
    t = np.asarray(t, dtype=float)
    g = np.asarray(groups)
    uniq = np.unique(g)
    gt = np.array([np.nanmin(t[g == u]) if np.isfinite(t[g == u]).any() else np.inf
                   for u in uniq])
    order = uniq[np.argsort(gt, kind="stable")]
    sizes = np.array([int((g == u).sum()) for u in order])
    cum = np.cumsum(sizes) / max(sizes.sum(), 1)
    tr_g = order[cum <= ratios[0]]
    va_g = order[(cum > ratios[0]) & (cum <= ratios[0] + ratios[1])]
    te_g = order[cum > ratios[0] + ratios[1]]
    sel = lambda gs: np.where(np.isin(g, gs))[0]
    return _guard(dict(train=sel(tr_g), val=sel(va_g), test=sel(te_g)), y)


def holdout_field_split(y: Sequence[int], field: Sequence[str],
                        ratios: Tuple[float, float, float],
                        seed: int = 0) -> Split:
    y = np.asarray(y, dtype=int)
    f = np.asarray(field).astype(str)
    uniq = np.unique(f)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    if len(uniq) < 3:
        raise ValueError("Need at least 3 distinct values to build a 3-way split "
                         "(found %d)" % len(uniq))
    n_tr = max(1, int(round(len(uniq) * ratios[0])))
    n_va = max(1, int(round(len(uniq) * ratios[1])))
    n_tr = min(n_tr, len(uniq) - 2)
    n_va = min(n_va, len(uniq) - n_tr - 1)
    tr_f, va_f, te_f = uniq[:n_tr], uniq[n_tr:n_tr + n_va], uniq[n_tr + n_va:]
    sel = lambda fs: np.where(np.isin(f, fs))[0]
    return _guard(dict(train=sel(tr_f), val=sel(va_f), test=sel(te_f)), y)


def grouped_cv(y: Sequence[int], groups: Sequence[str], n_folds: int = 5,
               seed: int = 0, val_frac: float = 0.2) -> List[Split]:
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray(y, dtype=int)
    g = np.asarray(groups).astype(str)
    n_folds = int(min(n_folds, max(2, len(np.unique(g)) // 2)))
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out: List[Split] = []
    for tr_idx, te_idx in skf.split(np.zeros(len(y)), y, g):
        inner = group_aware_split(y[tr_idx], g[tr_idx],
                                  (1.0 - val_frac, val_frac, 0.0), seed=seed)
        out.append(_guard(dict(train=tr_idx[inner["train"]],
                               val=tr_idx[inner["val"]],
                               test=te_idx), y))
    return out


def suggest_n_folds(groups: Sequence[str], y: Sequence[int]) -> int:
    g = np.asarray(groups).astype(str)
    y = np.asarray(y, dtype=int)
    per_class = [len(np.unique(g[y == c])) for c in np.unique(y)]
    m = int(min(per_class)) if per_class else 2
    if m >= 10:
        return 5
    if m >= 6:
        return 3
    return max(2, min(3, m))


def _guard(split: Split, y: np.ndarray) -> Split:
    y = np.asarray(y, dtype=int)
    for name in ("train", "val", "test"):
        split[name] = np.sort(np.asarray(split.get(name, []), dtype=np.int64))
    if len(split["val"]) == 0 and len(split["train"]) > 4:
        rng = np.random.default_rng(0)
        tr = split["train"]
        k = max(1, int(0.1 * len(tr)))
        pick = rng.choice(len(tr), size=k, replace=False)
        split["val"] = np.sort(tr[pick])
        split["train"] = np.sort(np.delete(tr, pick))
    return split


def check_leakage(split: Split, groups: Sequence[str],
                  ignore_pairs: Sequence[Tuple[str, str]] = ()) -> Dict[str, int]:
    g = np.asarray(groups).astype(str)
    sets = {k: set(g[v]) for k, v in split.items() if len(v)}
    keys = [k for k in ("train", "val", "test") if k in sets]
    skip = {frozenset(p) for p in ignore_pairs}
    out: Dict[str, int] = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            name = "%s_vs_%s" % (keys[i], keys[j])
            if frozenset((keys[i], keys[j])) in skip:
                out[name] = 0
                continue
            out[name] = len(sets[keys[i]] & sets[keys[j]])
    out["total_overlap"] = sum(out.values())
    return out


def describe(split: Split, y: Sequence[int], groups: Sequence[str],
             classes: Optional[List[str]] = None) -> Dict:
    y = np.asarray(y, dtype=int)
    g = np.asarray(groups).astype(str)
    d: Dict = {}
    for name, idx in split.items():
        d["n_" + name] = int(len(idx))
        d["frac_" + name] = float(len(idx) / max(len(y), 1))
        d["groups_" + name] = int(len(np.unique(g[idx]))) if len(idx) else 0
        if len(idx) and classes:
            counts = np.bincount(y[idx], minlength=len(classes))
            d["classes_present_" + name] = int((counts > 0).sum())
    d.update(check_leakage(split, g))
    return d


def make_split(store, protocol: str, ratio_key: str = C.MAIN_RATIO,
               seed: int = 0) -> Split:
    cfg = store.cfg
    y = store.y
    m = store.manifest
    ratios = C.SPLIT_RATIOS[ratio_key]

    if protocol == "group_aware":
        return group_aware_split(y, store.groups, ratios, seed=seed)
    if protocol == "random":
        return random_split(y, ratios, seed=seed)
    if protocol == "temporal":
        if not cfg.has_time:
            raise ValueError("%s has no usable timestamps" % store.ds)
        return temporal_split(y, m["t_start_s"].to_numpy(dtype=float),
                              store.groups, ratios)
    if protocol == "cross_session":
        if not cfg.has_session:
            raise ValueError("%s has no session identifiers" % store.ds)
        return holdout_field_split(y, m["session_id"].astype(str), ratios, seed=seed)
    if protocol == "cross_location":
        if not cfg.has_location:
            raise ValueError("%s has no location identifiers" % store.ds)
        return holdout_field_split(y, m["location_id"].astype(str), ratios, seed=seed)
    raise KeyError("Unknown protocol %r" % protocol)


def screening_split(store, seed: int = 0) -> Split:
    tr, va = C.SCREENING_DEV_SPLIT
    s = group_aware_split(store.y, store.groups, (tr, va, 0.0), seed=seed)
    return dict(train=s["train"], val=s["val"], test=s["val"])


def protocol_feasible(store, protocol: str, ratio_key: str = C.MAIN_RATIO,
                      seed: int = 0, min_train: int = 40, min_test: int = 20,
                      min_classes: int = 2) -> Tuple[bool, str]:
    try:
        if protocol == "grouped_cv":
            n_groups = int(len(np.unique(np.asarray(store.groups).astype(str))))
            if n_groups < 4:
                return False, "only %d independent groups" % n_groups
            return True, ""
        sp = make_split(store, protocol, ratio_key, seed=seed)
    except Exception as exc:
        return False, str(exc)
    y = np.asarray(store.y)
    if len(sp["train"]) < min_train:
        return False, "training partition too small (%d windows)" % len(sp["train"])
    if len(sp["test"]) < min_test:
        return False, "test partition too small (%d windows)" % len(sp["test"])
    for part in ("train", "test"):
        if len(np.unique(y[sp[part]])) < min_classes:
            return False, "%s partition has < %d classes" % (part, min_classes)
    return True, ""


def feasibility_table(stores: Dict[str, "object"],
                      ratio_key: str = C.MAIN_RATIO) -> "object":
    import pandas as pd
    rows = []
    for ds, st in stores.items():
        for proto in available_protocols(ds):
            ok, why = protocol_feasible(st, proto, ratio_key)
            rows.append(dict(dataset=ds, protocol=proto, feasible=ok, reason=why))
    return pd.DataFrame(rows)


def available_protocols(ds: str) -> List[str]:
    cfg = C.get(ds)
    out = ["group_aware", "random"]
    if cfg.has_time:
        out.append("temporal")
    if cfg.has_session:
        out.append("cross_session")
    if cfg.has_location:
        out.append("cross_location")
    out.append("grouped_cv")
    return out
