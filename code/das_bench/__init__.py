from __future__ import annotations

__version__ = "1.0.0"

from . import config
from . import io_das
from . import inventory
from . import explore
from . import cache
from . import segment
from . import preprocess
from . import represent
from . import splits
from . import models
from . import metrics
from . import runner
from . import robustness
from . import preservation
from . import stats
from . import efficiency
from . import viz

from .config import (
    DATASETS, DATASET_KEYS, FILTERS, NORMALIZERS, REPRESENTATIONS, MODELS,
    SPLIT_RATIOS, SPLIT_PROTOCOLS, MAIN_RATIO, SEEDS, SMOKE_TEST,
    get, results_dir, cache_dir, cross_dir, paper_dir, global_dir,
    ensure_dirs, dump_config, pipeline_codes, primary_metric,
)
from .cache import WindowStore, cache_exists, available_datasets
from .represent import Pipeline
from .runner import (
    ResultsTable, run_one, sweep, aggregate, rank_pipelines, shortlist,
    run_robustness, build_binary_features, get_store, improvement_over_raw,
)

__all__ = [
    "config", "io_das", "inventory", "explore", "cache", "segment", "preprocess",
    "represent", "splits", "models", "metrics", "runner", "robustness",
    "preservation", "stats", "efficiency", "viz",
    "DATASETS", "DATASET_KEYS", "FILTERS", "NORMALIZERS", "REPRESENTATIONS",
    "MODELS", "SPLIT_RATIOS", "SPLIT_PROTOCOLS", "MAIN_RATIO", "SEEDS",
    "SMOKE_TEST", "get", "results_dir", "cache_dir", "cross_dir", "paper_dir",
    "global_dir", "ensure_dirs", "dump_config", "pipeline_codes",
    "primary_metric", "WindowStore", "cache_exists", "available_datasets",
    "Pipeline", "ResultsTable", "run_one", "sweep", "aggregate",
    "rank_pipelines", "shortlist", "run_robustness", "build_binary_features",
    "get_store", "improvement_over_raw",
]


def setup_notebook(verbose: bool = True):
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    config.ensure_dirs()
    viz.setup()
    if verbose:
        env = efficiency.environment()
        print("das_bench %s  |  smoke_test=%s" % (__version__, config.SMOKE_TEST))
        print("  python %s, numpy %s, torch %s, cuda=%s"
              % (env.get("python"), env.get("numpy"), env.get("torch", "missing"),
                 env.get("cuda_available", "?")))
        if env.get("gpu"):
            print("  gpu: %s (%s GB)" % (env["gpu"], env.get("gpu_mem_gb", "?")))
        print("  results -> %s" % config.RESULTS_ROOT)
    return config
