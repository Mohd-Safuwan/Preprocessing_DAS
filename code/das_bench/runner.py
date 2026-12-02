from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import config as C
from . import metrics as M
from . import models
from . import splits as S
from .cache import WindowStore
from .represent import Pipeline, representation_note


class ResultsTable:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._done = set()
        if os.path.exists(path):
            import pandas as pd
            try:
                df = pd.read_csv(path)
                if "run_key" in df.columns:
                    self._done = set(df["run_key"].astype(str))
            except Exception:
                pass

    def __contains__(self, key: str) -> bool:
        return str(key) in self._done

    def append(self, row: Dict) -> None:
        import pandas as pd
        df = pd.DataFrame([row])
        header = not os.path.exists(self.path) or os.path.getsize(self.path) == 0
        df.to_csv(self.path, mode="a", header=header, index=False)
        if "run_key" in row:
            self._done.add(str(row["run_key"]))

    def load(self) -> "object":
        import pandas as pd
        if not os.path.exists(self.path):
            return pd.DataFrame()
        return pd.read_csv(self.path)

    def __len__(self) -> int:
        return len(self._done)


def run_key(**kw) -> str:
    payload = json.dumps({k: str(v) for k, v in sorted(kw.items())}, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


_STORES: Dict[str, WindowStore] = {}


def get_store(ds: str) -> WindowStore:
    if ds not in _STORES:
        _STORES[ds] = WindowStore(ds)
    return _STORES[ds]


def clear_stores() -> None:
    _STORES.clear()


def run_one(ds: str,
            filter_code: str = "F0",
            norm_code: str = "N2",
            representation: str = "R2",
            model_name: str = "cnn2d",
            protocol: str = "group_aware",
            ratio_key: str = C.MAIN_RATIO,
            seed: int = 0,
            split: Optional[Dict[str, np.ndarray]] = None,
            subset: Optional[Sequence[int]] = None,
            store: Optional[WindowStore] = None,
            extra: Optional[Dict] = None,
            keep_model: bool = False,
            verbose: bool = False) -> Dict:
    store = store or get_store(ds)
    cfg = store.cfg
    t_start = time.perf_counter()

    if split is None:
        if protocol == "screening":
            split = S.screening_split(store, seed=seed)
        else:
            split = S.make_split(store, protocol, ratio_key, seed=seed)
    if subset is not None:
        keep = set(np.asarray(subset).tolist())
        split = {k: np.array([i for i in v if i in keep], dtype=np.int64)
                 for k, v in split.items()}

    tr, va, te = split["train"], split["val"], split["test"]
    if len(tr) == 0 or len(te) == 0:
        raise ValueError("Empty partition for %s/%s (train=%d test=%d)"
                         % (ds, protocol, len(tr), len(te)))

    pipe = Pipeline(ds, filter_code, norm_code, representation)
    t_pp = time.perf_counter()
    pipe.fit(store, tr)
    Xtr = pipe.transform(store, tr)
    Xva = pipe.transform(store, va)
    Xte = pipe.transform(store, te)
    preprocess_seconds = time.perf_counter() - t_pp

    ytr, yva, yte = store.y[tr], store.y[va], store.y[te]
    n_classes = max(int(store.y.max()) + 1, len(cfg.classes))

    res = models.fit_predict(model_name, Xtr, ytr, Xva, yva, Xte, yte,
                             n_classes=n_classes, seed=seed, verbose=verbose)

    val_metrics = M.compute(yva, res["proba_val"], cfg.task_type, n_classes)
    test_metrics = M.compute(yte, res["proba_test"], cfg.task_type, n_classes)

    row: Dict = dict(
        dataset=ds, filter=filter_code, norm=norm_code,
        pipeline="%s|%s" % (filter_code, norm_code),
        representation=representation, model=model_name,
        protocol=protocol, ratio=ratio_key, seed=seed,
        n_train=len(tr), n_val=len(va), n_test=len(te),
        frac_train=len(tr) / max(len(tr) + len(va) + len(te), 1),
        frac_val=len(va) / max(len(tr) + len(va) + len(te), 1),
        frac_test=len(te) / max(len(tr) + len(va) + len(te), 1),
        n_groups_train=int(len(np.unique(store.groups[tr]))),
        n_groups_test=int(len(np.unique(store.groups[te]))),
        n_classes=n_classes,
        primary_metric=C.primary_metric(ds),
        preprocess_seconds=preprocess_seconds,
        preprocess_seconds_per_sample=preprocess_seconds / max(len(tr) + len(va) + len(te), 1),
        train_seconds=res["train_seconds"],
        infer_seconds_per_sample=res["infer_seconds_per_sample"],
        n_parameters=res["n_parameters"],
        spikes_per_sample=res["spikes_per_sample"],
        backend=res["backend"],
        best_epoch=res["best_epoch"],
        feature_shape=str(tuple(Xtr.shape[1:])),
        feature_mb=float(Xtr.nbytes / 1e6),
        representation_note=representation_note(ds, representation),
        degenerate_norm=bool(not cfg.spatial and norm_code == "N3"),
        total_seconds=time.perf_counter() - t_start,
    )
    row.update({"val_" + k: v for k, v in val_metrics.items()})
    row.update({"test_" + k: v for k, v in test_metrics.items()})
    ignore = [("val", "test")] if protocol == "screening" else []
    row.update(S.check_leakage(split, store.groups, ignore_pairs=ignore))
    row["val_primary"] = float(val_metrics.get(C.primary_metric(ds), np.nan))
    row["test_primary"] = float(test_metrics.get(C.primary_metric(ds), np.nan))
    if extra:
        row.update(extra)
    key_fields = {k: row[k] for k in (
        "dataset", "filter", "norm", "representation", "model", "protocol",
        "ratio", "seed")}
    key_fields.update(extra or {})
    row["run_key"] = run_key(**key_fields)

    out = dict(row)
    if keep_model:
        out["_model"] = res["model"]
        out["_split"] = split
        out["_pipeline"] = pipe
        out["_proba_test"] = res["proba_test"]
        out["_y_test"] = yte
    return out


def sweep(configs: Iterable[Dict], table: ResultsTable, desc: str = "",
          store_cache: bool = True, verbose: bool = False) -> "object":
    try:
        from tqdm.auto import tqdm
    except Exception:
        tqdm = lambda x, **k: x

    configs = list(configs)
    n_run, n_skip, n_fail = 0, 0, 0
    for cfg in tqdm(configs, desc=desc or "sweep"):
        probe = dict(cfg)
        extra = probe.pop("extra", None) or {}
        key_fields = dict(
            dataset=probe.get("ds"), filter=probe.get("filter_code", "F0"),
            norm=probe.get("norm_code", "N2"),
            representation=probe.get("representation", "R2"),
            model=probe.get("model_name", "cnn2d"),
            protocol=probe.get("protocol", "group_aware"),
            ratio=probe.get("ratio_key", C.MAIN_RATIO),
            seed=probe.get("seed", 0))
        key_fields.update(extra)
        key = run_key(**key_fields)
        if key in table:
            n_skip += 1
            continue
        try:
            row = run_one(extra=extra, verbose=verbose, **probe)
            table.append({k: v for k, v in row.items() if not k.startswith("_")})
            n_run += 1
        except Exception as exc:
            n_fail += 1
            print("  FAILED %s: %s" % (
                {k: probe.get(k) for k in ("ds", "filter_code", "norm_code",
                                           "representation", "model_name",
                                           "protocol", "seed")}, exc))
        if not store_cache:
            clear_stores()
    print("sweep %-28s run=%d skipped=%d failed=%d (table now %d rows)"
          % (desc, n_run, n_skip, n_fail, len(table)))
    return table.load()


def run_robustness(ds: str, filter_code: str, norm_code: str,
                   representation: str = "R2", model_name: str = "cnn2d",
                   protocol: str = "group_aware", ratio_key: str = C.MAIN_RATIO,
                   seed: int = 0, corruptions: Optional[Dict] = None,
                   store: Optional[WindowStore] = None,
                   max_test: int = 600) -> List[Dict]:
    from . import robustness as R
    store = store or get_store(ds)
    cfg = store.cfg
    corruptions = corruptions or R.corruption_plan(ds)

    base = run_one(ds, filter_code, norm_code, representation, model_name,
                   protocol, ratio_key, seed, store=store, keep_model=True)
    model = base["_model"]
    pipe = base["_pipeline"]
    te = base["_split"]["test"]
    if len(te) > max_test:
        te = np.asarray(te)[np.linspace(0, len(te) - 1, max_test).astype(int)]
    yte = store.y[te]
    raw = store.load(te)

    def _score(X):
        if model_name == "tree":
            p, _t, _s = models.predict_tree(model, X)
        else:
            p, _t, _s = models.predict_torch(model, X)
        return M.compute(yte, p, cfg.task_type)

    clean = _score(pipe.transform_array(raw, store.fs))
    clean_primary = clean[C.primary_metric(ds)]

    rows: List[Dict] = []
    common = dict(dataset=ds, filter=filter_code, norm=norm_code,
                  pipeline="%s|%s" % (filter_code, norm_code),
                  representation=representation, model=model_name,
                  protocol=protocol, ratio=ratio_key, seed=seed,
                  n_test=len(te), primary_metric=C.primary_metric(ds))
    rows.append(dict(common, corruption="none", level=0.0, level_name="clean",
                     dataset_specific=False, clean_primary=clean_primary,
                     test_primary=clean_primary, abs_degradation=0.0,
                     rel_degradation=0.0,
                     **{"test_" + k: v for k, v in clean.items()}))

    for name, spec in corruptions.items():
        for i, lv in enumerate(spec["levels"]):
            xc = R.apply(raw, name, float(lv), store.fs, seed=seed)
            met = _score(pipe.transform_array(xc, store.fs))
            prim = met[C.primary_metric(ds)]
            deg = M.degradation(clean_primary, prim)
            rows.append(dict(common, corruption=name, level=float(lv),
                             level_name=R.level_name(i),
                             dataset_specific=bool(spec.get("dataset_specific", False)),
                             clean_primary=clean_primary, test_primary=prim,
                             **deg, **{"test_" + k: v for k, v in met.items()}))
    for r in rows:
        r["run_key"] = run_key(dataset=ds, filter=filter_code, norm=norm_code,
                               representation=representation, model=model_name,
                               protocol=protocol, ratio=ratio_key, seed=seed,
                               corruption=r["corruption"], level=r["level"])
    return rows


def build_binary_features(ds: str, filter_code: str, norm_code: str,
                          representation: str = "R3",
                          idx: Optional[Sequence[int]] = None,
                          fit_idx: Optional[Sequence[int]] = None,
                          store: Optional[WindowStore] = None,
                          max_windows: Optional[int] = None,
                          seed: int = 0):
    store = store or get_store(ds)
    b = store.binary_labels()
    valid = np.where(b >= 0)[0]
    if idx is not None:
        valid = np.intersect1d(valid, np.asarray(idx))
    if max_windows and len(valid) > max_windows:
        rng = np.random.default_rng(seed)
        keep = []
        for lab in (0, 1):
            sel = valid[b[valid] == lab]
            keep.append(rng.choice(sel, size=min(len(sel), max_windows // 2),
                                   replace=False))
        valid = np.sort(np.concatenate(keep))
    pipe = Pipeline(ds, filter_code, norm_code, representation)
    pipe.fit(store, np.asarray(fit_idx if fit_idx is not None else valid))
    X = pipe.transform(store, valid)
    return X, b[valid], valid, store, pipe


def aggregate(df: "object", by: Sequence[str], metric: str = "test_primary") -> "object":
    import pandas as pd
    if df is None or len(df) == 0:
        return pd.DataFrame()
    g = df.groupby(list(by))[metric]
    out = g.agg(["mean", "std", "count", "min", "max"]).reset_index()
    out = out.rename(columns={"mean": metric + "_mean", "std": metric + "_std",
                              "count": "n_seeds", "min": metric + "_min",
                              "max": metric + "_max"})
    return out.sort_values(metric + "_mean", ascending=False).reset_index(drop=True)


def rank_pipelines(df: "object", metric: str = "test_primary",
                   by: str = "pipeline") -> "object":
    import pandas as pd
    agg = aggregate(df, ["dataset", by], metric)
    if len(agg) == 0:
        return agg
    agg["rank"] = agg.groupby("dataset")[metric + "_mean"].rank(
        ascending=False, method="min").astype(int)
    agg["seed_spread"] = agg[metric + "_max"] - agg[metric + "_min"]
    return agg.sort_values(["dataset", "rank"]).reset_index(drop=True)


def shortlist(df: "object", ds: str, n: int = C.N_SHORTLIST,
              metric: str = "val_primary") -> List[str]:
    sub = df[df["dataset"] == ds] if "dataset" in df.columns else df
    agg = aggregate(sub, ["pipeline"], metric)
    if len(agg) == 0:
        return []
    agg["score"] = agg[metric + "_mean"] - agg[metric + "_std"].fillna(0.0)
    agg = agg.sort_values("score", ascending=False)
    return list(agg["pipeline"].head(n))


def improvement_over_raw(df: "object", metric: str = "test_primary",
                         raw_pipeline: str = "F0|N0") -> "object":
    import pandas as pd
    agg = aggregate(df, ["dataset", "pipeline"], metric)
    if len(agg) == 0:
        return agg
    base = agg[agg["pipeline"] == raw_pipeline].set_index("dataset")[metric + "_mean"]
    agg["raw_baseline"] = agg["dataset"].map(base)
    agg["improvement"] = agg[metric + "_mean"] - agg["raw_baseline"]
    agg["rel_improvement"] = agg["improvement"] / agg["raw_baseline"].replace(0, np.nan)
    return agg
