from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(PROJECT_ROOT) if os.path.basename(PROJECT_ROOT) == "Experiment" else PROJECT_ROOT

DATASET_ROOT = os.environ.get("DAS_BENCH_DATASETS") or os.path.join(PROJECT_ROOT, "Datasets")
EXPERIMENT_ROOT = os.path.join(PROJECT_ROOT, "Experiment")
RESULTS_ROOT = os.environ.get("DAS_BENCH_RESULTS") or os.path.join(PROJECT_ROOT, "Results")

CROSS_DIR = os.path.join(RESULTS_ROOT, "_cross_dataset")
GLOBAL_DIR = os.path.join(RESULTS_ROOT, "_global")
PAPER_DIR = os.path.join(RESULTS_ROOT, "_paper")

RAW_DIRS = {
    "Utah_2024": "1. (Microseismic)_Utah_2024",
    "DAS_10": "2. (Enviromental_Sound)_DAS_10_2026",
    "Brno": "3. (Perimeter_Security)_Brno_2024",
    "Xiamen": "4. (Railways)_Xiamen_2025",
    "Brienz": "5. (Rock_Slope_Failures)_Brienz_2023",
    "Fin_Whale": "6. (Marine_bioacoustics)_Fin_Whale_2025",
}

DATASET_KEYS: List[str] = [
    "Utah_2024",
    "DAS_10",
    "Brno",
    "Xiamen",
    "Brienz",
    "Fin_Whale",
]


def raw_dir(ds: str) -> str:
    return os.path.join(DATASET_ROOT, RAW_DIRS[ds])


def results_dir(ds: str, *parts: str) -> str:
    p = os.path.join(RESULTS_ROOT, ds, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def global_dir(*parts: str) -> str:
    p = os.path.join(GLOBAL_DIR, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def cross_dir(*parts: str) -> str:
    p = os.path.join(CROSS_DIR, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def paper_dir(*parts: str) -> str:
    p = os.path.join(PAPER_DIR, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def cache_dir(ds: str) -> str:
    return results_dir(ds, "cache")


SMOKE_TEST: bool = os.environ.get("DAS_BENCH_SMOKE", "0") not in ("0", "", "false", "False")

SEEDS: List[int] = [0, 1, 2]
SCREENING_SEEDS: List[int] = [0, 1, 2]
N_SHORTLIST: int = 3

DEVICE: str = "cuda"
NUM_WORKERS: int = 0

TRAIN = dict(
    epochs=30 if not SMOKE_TEST else 2,
    batch_size=64,
    lr=1e-3,
    weight_decay=1e-4,
    patience=8 if not SMOKE_TEST else 1,
    max_train_minutes=12.0,
    amp=True,
)


FILTERS: Dict[str, str] = {
    "F0": "Raw (frozen ingest conditioning only)",
    "F1": "Domain-specific bandpass",
    "F2": "Median filtering / despiking",
    "F3": "Wavelet denoising",
    "F4": "Bandpass + wavelet denoising",
}

NORMALIZERS: Dict[str, str] = {
    "N0": "No normalization",
    "N1": "Training-global z-score",
    "N2": "Record-wise z-score",
    "N3": "Channel-wise temporal z-score",
    "N4": "Robust median/MAD scaling (record-wise)",
    "N5": "Min-max scaling (record-wise)",
}

REPRESENTATIONS: Dict[str, str] = {
    "R1": "Multichannel 1-D signal",
    "R2": "2-D time-channel image",
    "R3": "Short-time Fourier transform",
    "R4": "Continuous wavelet transform",
}

MODELS: Dict[str, str] = {
    "cnn1d": "Compact 1-D CNN",
    "cnn2d": "Compact 2-D CNN",
    "tree": "Gradient-boosted trees (XGBoost if available, else HistGradientBoosting)",
    "snn": "Compact spiking neural network (LIF, surrogate gradient)",
}

SCREENING_REPRESENTATION = "R2"
SCREENING_MODEL = "cnn2d"


@dataclass
class DatasetConfig:
    key: str
    title: str
    application: str
    task: str
    task_type: str

    native_fs: float
    cache_fs: float
    n_channels: int
    win_sec: float
    hop_sec: float
    dx_m: Optional[float]
    ch_step: int = 1

    classes: List[str] = field(default_factory=list)
    bandpass: Tuple[float, float] = (1.0, 100.0)
    median_kernel_ms: float = 5.0
    wavelet: str = "db4"
    wavelet_level: int = 4

    image_shape: Tuple[int, int] = (128, 256)
    spatial: bool = True

    max_windows: int = 4000
    max_per_class: Optional[int] = None

    group_field: str = "group_id"
    session_field: str = "session_id"
    location_field: str = "location_id"
    has_time: bool = True
    has_session: bool = True
    has_location: bool = False

    event_classes: List[str] = field(default_factory=list)
    background_classes: List[str] = field(default_factory=list)

    notes: str = ""

    @property
    def win_samples(self) -> int:
        return int(round(self.win_sec * self.cache_fs))

    @property
    def hop_samples(self) -> int:
        return int(round(self.hop_sec * self.cache_fs))

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def aperture_m(self) -> Optional[float]:
        if self.dx_m is None:
            return None
        return self.n_channels * self.dx_m * self.ch_step

    @property
    def window_shape(self) -> Tuple[int, int]:
        return (self.n_channels, self.win_samples)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(
            win_samples=self.win_samples,
            n_classes=self.n_classes,
            aperture_m=self.aperture_m,
        )
        return d


UTAH = DatasetConfig(
    key="Utah_2024",
    title="Utah FORGE April 2024",
    application="Geothermal / subsurface microseismic monitoring",
    task="Microseismic event vs. background noise",
    task_type="binary",
    native_fs=4000.0,
    cache_fs=1000.0,
    n_channels=256,
    win_sec=1.0,
    hop_sec=1.0,
    dx_m=1.02,
    ch_step=5,
    classes=["noise", "microseismic"],
    bandpass=(10.0, 400.0),
    median_kernel_ms=3.0,
    wavelet="db4",
    wavelet_level=4,
    image_shape=(128, 256),
    max_windows=4000,
    max_per_class=1500,
    has_time=True,
    has_session=True,
    has_location=False,
    event_classes=["microseismic"],
    background_classes=["noise"],
    notes=(
        "SEG-Y is little-endian; parsed with a manual reader. Event files carry "
        "500 ms of pre-event context (pre0500ms). Group id = event id for events "
        "and parent continuous recording for noise segments."
    ),
)

DAS10 = DatasetConfig(
    key="DAS_10",
    title="DAS-10 environmental sound",
    application="Environmental sound sensing",
    task="Ten-class environmental sound classification",
    task_type="multiclass",
    native_fs=20000.0,
    cache_fs=5000.0,
    n_channels=10,
    win_sec=1.0,
    hop_sec=1.0,
    dx_m=None,
    ch_step=1,
    classes=[
        "background", "chainsaw", "door_wood_knock", "drilling", "glass_breaking",
        "hand_saw", "jackhammer", "rain", "thunderstorm", "train",
    ],
    bandpass=(50.0, 2000.0),
    median_kernel_ms=1.0,
    wavelet="db6",
    wavelet_level=5,
    image_shape=(128, 256),
    max_windows=10000,
    max_per_class=1000,
    has_time=False,
    has_session=False,
    has_location=False,
    event_classes=[
        "chainsaw", "door_wood_knock", "drilling", "glass_breaking", "hand_saw",
        "jackhammer", "rain", "thunderstorm", "train",
    ],
    background_classes=["background"],
    notes=(
        "SAMPLING RATE ASSUMED (native_fs=20 kHz, 5 s clips): the .mat files carry "
        "no metadata. Notebook 01 plots the PSD so the assumption can be checked. "
        "Group id = source file, so the five windows cut from one clip stay together."
    ),
)

BRNO = DatasetConfig(
    key="Brno",
    title="Brno / Czechia perimeter security DAS",
    application="Intrusion and perimeter security",
    task="Multiclass classification of security-relevant activities",
    task_type="multiclass",
    native_fs=20000.0,
    cache_fs=1000.0,
    n_channels=128,
    win_sec=2.0,
    hop_sec=1.0,
    dx_m=1.0209523,
    ch_step=1,
    classes=[
        "background", "car", "construction", "fence", "longboard",
        "manipulation", "openclose", "regular", "running", "walk",
    ],
    bandpass=(5.0, 400.0),
    median_kernel_ms=3.0,
    wavelet="db4",
    wavelet_level=4,
    image_shape=(128, 256),
    max_windows=4000,
    max_per_class=500,
    has_time=True,
    has_session=True,
    has_location=True,
    event_classes=[
        "car", "construction", "fence", "longboard", "manipulation",
        "openclose", "regular", "running", "walk",
    ],
    background_classes=["background"],
    notes=(
        "Spatial aperture is 128 channels (~131 m) centred on the annotated event "
        "channel; background windows use aperture centres drawn from a fixed grid "
        "on the same recordings. Group id = annotated event instance (curveN). "
        "Session id = recording file, location id = site prefix in the file name."
    ),
)

XIAMEN = DatasetConfig(
    key="Xiamen",
    title="Xiamen railway DAS",
    application="Railway and transportation monitoring",
    task="Six-class railway-event classification",
    task_type="multiclass",
    native_fs=8000.0,
    cache_fs=4000.0,
    n_channels=1,
    win_sec=2.0,
    hop_sec=1.0,
    dx_m=None,
    ch_step=1,
    classes=[
        "Background_Noise", "Cable_Deployment", "Drilling",
        "Rolling", "Tapping", "Train_Passing",
    ],
    bandpass=(20.0, 1500.0),
    median_kernel_ms=1.0,
    wavelet="db6",
    wavelet_level=5,
    image_shape=(128, 256),
    spatial=False,
    max_windows=8000,
    max_per_class=1500,
    has_time=False,
    has_session=False,
    has_location=False,
    event_classes=[
        "Cable_Deployment", "Drilling", "Rolling", "Tapping", "Train_Passing",
    ],
    background_classes=["Background_Noise"],
    notes=(
        "SINGLE CHANNEL dataset: the released .mat files contain one extracted "
        "trace, not a channel gather. Consequences that are reported with every "
        "result: N3 (channel-wise z) is mathematically identical to N2, and R2 "
        "(time-channel image) is replaced by a frame-stacked pseudo-image. "
        "Group id = source file."
    ),
)

BRIENZ = DatasetConfig(
    key="Brienz",
    title="Brienz rock-slope DAS",
    application="Rock-slope failure and natural hazards",
    task="Four-class event classification (class 2 = rockfall)",
    task_type="multiclass",
    native_fs=20.0,
    cache_fs=20.0,
    n_channels=512,
    win_sec=25.6,
    hop_sec=20.48,
    dx_m=4.0,
    ch_step=1,
    classes=["class0", "class1", "rockfall", "class3"],
    bandpass=(1.0, 9.0),
    median_kernel_ms=150.0,
    wavelet="db4",
    wavelet_level=3,
    image_shape=(128, 256),
    max_windows=2000,
    max_per_class=None,
    has_time=True,
    has_session=True,
    has_location=False,
    event_classes=["rockfall"],
    background_classes=["class0"],
    notes=(
        "Segment grid is inherited from the original study and frozen: 512 samples "
        "(25.6 s) with a 409.6-sample (20.48 s) hop starting 2023-05-16 12:50:00 UTC, "
        "channels 200-711 (800-2844 m). Class 2 is the rockfall class validated "
        "against radar in the source publication. Group id = calendar day, "
        "session id = calendar day, so nothing from one acquisition day is split."
    ),
)

FIN_WHALE = DatasetConfig(
    key="Fin_Whale",
    title="Fin-whale DAS (MedSea / Svalbard / OOI South)",
    application="Marine bioacoustics",
    task="Fin-whale 20 Hz call vs. background",
    task_type="binary",
    native_fs=200.0,
    cache_fs=100.0,
    n_channels=256,
    win_sec=5.0,
    hop_sec=2.5,
    dx_m=4.08,
    ch_step=8,
    classes=["background", "fin_whale_call"],
    bandpass=(14.0, 30.0),
    median_kernel_ms=50.0,
    wavelet="db4",
    wavelet_level=3,
    image_shape=(128, 256),
    max_windows=3000,
    max_per_class=None,
    has_time=True,
    has_session=True,
    has_location=True,
    event_classes=["fin_whale_call"],
    background_classes=["background"],
    notes=(
        "Only four data files exist across three deployments, and the annotations "
        "give a single call per file (apex, offset, start time). Window labels are "
        "therefore derived from the theoretical time-of-arrival hyperbola "
        "t(x) = t0 + sqrt(offset^2 + (x-apex)^2)/c with c=1490 m/s and a 30 m whale "
        "depth, exactly as in the source annotation procedure. Labels are weak; "
        "this is reported as a limitation. Group/session/location id = deployment."
    ),
)

DATASETS: Dict[str, DatasetConfig] = {
    "Utah_2024": UTAH,
    "DAS_10": DAS10,
    "Brno": BRNO,
    "Xiamen": XIAMEN,
    "Brienz": BRIENZ,
    "Fin_Whale": FIN_WHALE,
}


def get(ds: str) -> DatasetConfig:
    if ds not in DATASETS:
        raise KeyError("Unknown dataset %r. Known: %s" % (ds, list(DATASETS)))
    return DATASETS[ds]


SPLIT_RATIOS: Dict[str, Tuple[float, float, float]] = {
    "R1_60_20_20": (0.60, 0.20, 0.20),
    "R2_70_15_15": (0.70, 0.15, 0.15),
    "R3_80_10_10": (0.80, 0.10, 0.10),
}
MAIN_RATIO = "R2_70_15_15"
SCREENING_DEV_SPLIT = (0.80, 0.20)

SPLIT_PROTOCOLS = [
    "group_aware",
    "random",
    "temporal",
    "cross_session",
    "cross_location",
    "grouped_cv",
]

N_SPLIT_REPEATS = 3 if not SMOKE_TEST else 1


CORRUPTIONS = {
    "gaussian_noise":     dict(levels=[0.1, 0.3, 1.0], unit="x signal RMS"),
    "impulsive_noise":    dict(levels=[0.001, 0.005, 0.02], unit="fraction of samples"),
    "channel_dropout":    dict(levels=[0.05, 0.15, 0.35], unit="fraction of channels"),
    "channel_mask":       dict(levels=[0.05, 0.15, 0.35], unit="contiguous fraction"),
    "amplitude_scale":    dict(levels=[0.2, 0.5, 1.0], unit="log-uniform +/- decades"),
    "narrowband_interf":  dict(levels=[0.1, 0.3, 1.0], unit="x signal RMS"),
}
CORRUPTION_LEVEL_NAMES = ["mild", "moderate", "severe"]


PRIMARY_METRIC = {"binary": "auprc", "multiclass": "macro_f1"}

BINARY_METRICS = [
    "auprc", "macro_f1", "balanced_accuracy", "mcc", "precision", "recall",
    "sensitivity", "specificity", "brier", "ece", "roc_auc", "accuracy",
]
MULTICLASS_METRICS = [
    "macro_f1", "balanced_accuracy", "mcc", "macro_precision", "macro_recall",
    "ece", "accuracy", "weighted_f1",
]


def primary_metric(ds: str) -> str:
    return PRIMARY_METRIC[get(ds).task_type]


def metric_list(ds: str) -> List[str]:
    return BINARY_METRICS if get(ds).task_type == "binary" else MULTICLASS_METRICS


def ensure_dirs() -> None:
    for d in (RESULTS_ROOT, CROSS_DIR, GLOBAL_DIR, PAPER_DIR):
        os.makedirs(d, exist_ok=True)
    for ds in DATASET_KEYS:
        for sub in (
            "cache", "exp0_exploration", "exp0_manifest", "exp1_screening",
            "exp2_splits", "exp3_representation", "exp4_models",
            "exp5_robustness", "exp6_preservation", "exp8_transfer",
            "exp9_ablation", "exp10_efficiency", "figures", "tables",
        ):
            os.makedirs(os.path.join(RESULTS_ROOT, ds, sub), exist_ok=True)
    for sub in ("tables", "figures"):
        os.makedirs(os.path.join(CROSS_DIR, sub), exist_ok=True)
        os.makedirs(os.path.join(PAPER_DIR, sub), exist_ok=True)
    os.makedirs(os.path.join(PAPER_DIR, "split_manifests"), exist_ok=True)


def dump_config(path: Optional[str] = None) -> str:
    path = path or os.path.join(global_dir(), "config.json")
    payload = {
        "project_root": PROJECT_ROOT,
        "dataset_root": DATASET_ROOT,
        "results_root": RESULTS_ROOT,
        "smoke_test": SMOKE_TEST,
        "seeds": SEEDS,
        "train": TRAIN,
        "filters": FILTERS,
        "normalizers": NORMALIZERS,
        "representations": REPRESENTATIONS,
        "models": MODELS,
        "split_ratios": SPLIT_RATIOS,
        "split_protocols": SPLIT_PROTOCOLS,
        "corruptions": CORRUPTIONS,
        "datasets": {k: v.to_dict() for k, v in DATASETS.items()},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def pipeline_codes() -> List[str]:
    return ["%s|%s" % (f, n) for f in FILTERS for n in NORMALIZERS]
