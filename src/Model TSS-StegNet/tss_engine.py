"""Training, cross-validation, testing, visualization, and inference engine for TSS-StegNet.

Artifacts are saved to ``Result/TSS-StegNet-<Algo>-<bpp>-<Seed> <Backend>-<Config>/``:
  - ``Train/``   : config.json, epoch_log.csv, history.json, epoch_report.txt, best_report.txt,
                   last.pt, best_acc.pt, best_loss.pt, best_roc-auc.pt,
                   train_vs_val_curves.png, checkpoints_metrics_comparison.png,
                   checkpoints_confusion_comparison.png, checkpoints_comparison.json
  - ``Testing/`` : test_metrics.json (Acc, ROC-AUC, TPR, FPR, TPR@FPR=0.05, P_E),
                   predictions.csv (joint score + one pre-neck auxiliary score per path),
                   test_confusion_matrix.png, test_roc_curve.png
"""
from __future__ import annotations

import csv
import gc
import json
import math
import shutil
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tss_stegnet import (
    PATH_NAMES,
    BatchRenorm1d,
    BatchRenorm2d,
    TSSStegNet,
    TSSStegNetConfig,
    count_parameters,
    estimate_gmacs,
    inference_parameters,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_NAME = "TSS-StegNet"
ALGORITHMS = ("S-UNIWARD", "WOW", "HILL")
BACKENDS = ("matlab", "python")
SPLIT_MODES = ("holdout", "cv_no_val", "cv_with_val")
OPTIMIZERS = ("adamw", "adam", "sgd", "radam", "rmsprop")
SCHEDULERS = ("cosine", "static", "step", "multistep", "plateau", "linear")
SELECT_METRICS = ("roc_auc", "accuracy", "loss")
RETIRED_KEYS = {"arch", "model_scale", "mpr_lambda", "mpr_margin", "mpr_hard_gamma", "center_lambda", "data_root"}


def repo_root_from_here() -> Path:
    """Resolve repository root from ``src/Model TSS-StegNet/tss_engine.py``."""
    return Path(__file__).resolve().parents[2]


DEFAULT_CONFIG: dict[str, Any] = {
    "dataset_root": None,
    "result_root": None,
    "dataset_variant": "256x256",
    "backend": "matlab",
    "algorithm": "S-UNIWARD",
    "payload": 0.4,
    "split_mode": "holdout",
    "split_file": "auto",
    "cv_fold": 0,
    "cv_folds": 5,
    "config_name": "auto",
    "existing_action": "continue",
    "epochs": 150,
    "batch_size": 32,
    "optimizer": "adamw",
    "lr": 5e-4,
    "min_lr": 1e-6,
    "momentum": 0.9,
    "weight_decay": 1e-4,
    "srm_lr_mult": 0.1,
    "betas": (0.9, 0.999),
    "grad_clip": 1.0,
    "lr_scheduler": "cosine",
    "lr_step_size": 30,
    "lr_gamma": 0.5,
    "lr_milestones": (60, 100),
    "plateau_factor": 0.5,
    "plateau_patience": 5,
    "warmup_epochs": 5,
    "aux_weight": 0.3,
    "midpoint_loss_weight": 0.0,
    "midpoint_loss_beta": 1.0,
    "rel_midpoint_loss_weight": 0.0,
    "rel_midpoint_tau": 0.25,
    "label_smoothing": 0.0,
    "ema_decay": 0.995,
    "renorm_warmup_epochs": 5,
    "renorm_ramp_epochs": 15,
    "amp": True,
    "amp_dtype": "auto",
    "channels_last": True,
    "memory_saver": "balanced",
    "workers": 0,
    "device": "auto",
    "seed": 2026,
    "log_every": 75,
    "bn_recal_pairs": 0,
    "train_eval_pairs": 0,
    "calibrate_bias": False,
    "validate_raw_weights": False,
    "select_metric": "roc_auc",
    "early_stopping_patience": 30,
    "early_stopping_skip_epochs": 75,
    "init_from": None,
    "max_train_pairs": None,
    "max_eval_pairs": None,
    "model": {},
}

# Keys ignored when comparing config equality for resume vs mismatch checks.
VOLATILE_KEYS = {
    "dataset_root",
    "result_root",
    "device",
    "workers",
    "log_every",
    "memory_saver",
    "amp_dtype",
    "channels_last",
    "max_eval_pairs",
    "init_from",
    "validate_raw_weights",
    "existing_action",
    "config_name",
}


# --------------------------------------------------------------------------- #
# Normalization & naming helpers
# --------------------------------------------------------------------------- #
def normalize_algorithm_name(name: str) -> str:
    """Map aliases (e.g. ``S_UNIWARD``, ``suniward``) to ``S-UNIWARD``, ``WOW``, or ``HILL``."""
    cleaned = str(name).strip().upper().replace("_", "-")
    if cleaned in ("S-UNIWARD", "SUNIWARD"):
        return "S-UNIWARD"
    if cleaned in ("WOW", "HILL"):
        return cleaned
    return str(name).strip()


def normalize_backend_name(backend: str) -> str:
    value = str(backend).strip().lower()
    if value not in BACKENDS:
        raise ValueError(f"Unsupported backend '{backend}'; expected one of {BACKENDS}.")
    return value


def backend_title(backend: str) -> str:
    return "Matlab" if normalize_backend_name(backend) == "matlab" else "Python"


def payload_tag(payload: float) -> str:
    return f"{float(payload):g} bpp"


def make_config(**overrides: Any) -> dict[str, Any]:
    """Validate and normalize a full TSS-StegNet run configuration dictionary."""
    cleaned = {k: v for k, v in overrides.items() if k not in RETIRED_KEYS}
    unknown = set(cleaned) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    cfg: dict[str, Any] = {**DEFAULT_CONFIG, **cleaned}
    cfg["algorithm"] = normalize_algorithm_name(cfg["algorithm"])
    cfg["backend"] = normalize_backend_name(cfg["backend"])
    cfg["payload"] = float(cfg["payload"])
    betas_raw = tuple(float(x) for x in cfg["betas"])
    if len(betas_raw) != 2:
        raise ValueError("betas must contain exactly 2 floats.")
    cfg["betas"] = (betas_raw[0], betas_raw[1])
    cfg["lr_milestones"] = tuple(int(x) for x in cfg["lr_milestones"])
    cfg["optimizer"] = str(cfg["optimizer"]).lower()
    cfg["lr_scheduler"] = str(cfg["lr_scheduler"]).lower()
    cfg["split_mode"] = str(cfg["split_mode"]).lower()
    cfg["select_metric"] = str(cfg["select_metric"]).lower()
    cfg["existing_action"] = str(cfg["existing_action"]).lower()
    cfg["model"] = dict(TSSStegNetConfig(**dict(cfg["model"])))

    if cfg["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
    if cfg["lr_scheduler"] not in SCHEDULERS:
        raise ValueError(f"lr_scheduler must be one of {SCHEDULERS}")
    if cfg["split_mode"] not in SPLIT_MODES:
        raise ValueError(f"split_mode must be one of {SPLIT_MODES}")
    if cfg["select_metric"] not in SELECT_METRICS:
        raise ValueError(f"select_metric must be one of {SELECT_METRICS}")
    if cfg["batch_size"] < 4 or cfg["batch_size"] % 2 != 0:
        raise ValueError("batch_size is total image count and must be even >= 4.")
    if cfg["epochs"] < 1 or cfg["lr"] <= 0:
        raise ValueError("epochs must be >= 1 and lr > 0.")
    if cfg["aux_weight"] < 0 or cfg["midpoint_loss_weight"] < 0 or cfg["midpoint_loss_beta"] <= 0:
        raise ValueError("aux_weight >= 0, midpoint_loss_weight >= 0, and midpoint_loss_beta > 0 required.")
    if not (0 <= cfg["label_smoothing"] < 0.5 and 0 <= cfg["ema_decay"] < 1):
        raise ValueError("label_smoothing must be in [0, 0.5) and ema_decay in [0, 1).")
    if cfg["warmup_epochs"] < 0 or cfg["early_stopping_patience"] < 0 or cfg["early_stopping_skip_epochs"] < 0:
        raise ValueError("warmup_epochs, early_stopping_patience, and early_stopping_skip_epochs must be >= 0.")
    return cfg


def resolve_device(device: str | None = "auto") -> str:
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(device)


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_runtime() -> None:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def write_json(path: Path | str, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_checkpoint(path: Path | str, state: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path | str, map_location: str = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def _print(text: str) -> None:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(text.encode(encoding, errors="replace").decode(encoding), flush=True)


def _resolve_amp_config(
    device: str, amp: bool, amp_dtype: str = "auto"
) -> tuple[torch.dtype, bool, bool, str]:
    """Select fastest exact AMP precision: BF16 (no GradScaler) on Ampere/L4+, else FP16+GradScaler."""
    if not (bool(amp) and device.startswith("cuda")):
        return torch.float32, False, False, "FP32"
    req = str(amp_dtype or "auto").strip().lower()
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    if req == "bf16":
        if bf16_ok:
            return torch.bfloat16, True, False, "AMP BF16"
        return torch.float16, True, True, "AMP FP16 (BF16 unsupported fallback)"
    if req == "fp16":
        return torch.float16, True, True, "AMP FP16"
    if bf16_ok:
        return torch.bfloat16, True, False, "AMP BF16"
    return torch.float16, True, True, "AMP FP16"


def _autocast(device: str, enabled: bool, dtype: torch.dtype = torch.float16) -> torch.autocast:
    return torch.autocast(
        device_type="cuda" if device.startswith("cuda") else "cpu",
        dtype=dtype,
        enabled=bool(enabled and device.startswith("cuda")),
    )


def _grad_scaler(enabled: bool) -> torch.amp.GradScaler:
    return torch.amp.GradScaler("cuda", enabled=enabled)


# --------------------------------------------------------------------------- #
# Dataset resolution, backend validation, and PairDataset
# --------------------------------------------------------------------------- #
def read_pgm(path: Path | str) -> np.ndarray:
    """Fast binary P5 PGM reader with PIL fallback."""
    data = Path(path).read_bytes()
    if data[:2] == b"P5":
        try:
            pos = 2
            vals: list[int] = []
            while len(vals) < 3:
                while data[pos : pos + 1].isspace():
                    pos += 1
                if data[pos : pos + 1] == b"#":
                    pos = data.index(b"\n", pos) + 1
                    continue
                end = pos
                while not data[end : end + 1].isspace():
                    end += 1
                vals.append(int(data[pos:end]))
                pos = end
            pos += 1
            width, height, max_val = vals
            if max_val == 255 and len(data) - pos == width * height:
                return np.frombuffer(data, dtype=np.uint8, count=width * height, offset=pos).reshape(height, width)
        except (ValueError, IndexError):
            pass
    from PIL import Image

    with Image.open(path) as img:
        return np.array(img.convert("L"), dtype=np.uint8)


def _resolve_split_csv(dataset_root: Path, config: dict[str, Any]) -> Path:
    splits_dir = dataset_root / "Splits" / config["dataset_variant"]
    backend = config["backend"]
    explicit = config.get("split_file", "auto")
    if explicit and explicit != "auto":
        cand = Path(explicit) if Path(explicit).is_absolute() else splits_dir / str(explicit)
        if not cand.is_file():
            raise FileNotFoundError(f"Split file not found: {cand}")
        if f"-{backend}." not in cand.name.lower() and not cand.name.lower().endswith(f"-{backend}.csv"):
            raise ValueError(
                f"Backend mismatch on split file '{cand.name}': expected '-{backend}.csv'."
            )
        return cand

    seed = int(config["seed"])
    mode = config["split_mode"]
    folds = int(config["cv_folds"])
    if mode == "holdout":
        cand = splits_dir / f"split-{seed}-{backend}.csv"
    elif mode == "cv_no_val":
        cand = splits_dir / f"split-{seed}-cv{folds}-noval-{backend}.csv"
    else:
        cand = splits_dir / f"split-{seed}-cv{folds}-val-{backend}.csv"
    if not cand.is_file():
        raise FileNotFoundError(
            f"Expected split manifest '{cand}' not found. Run {backend} preprocessing split first."
        )
    return cand


def resolve_data_paths(config: dict[str, Any]) -> tuple[Path, Path, Path]:
    """Resolve and strictly validate Cover, Stego, and Split paths for matching backend."""
    root = Path(config["dataset_root"]) if config.get("dataset_root") else repo_root_from_here() / "Dataset"
    variant = str(config["dataset_variant"])
    backend = normalize_backend_name(config["backend"])
    algo = normalize_algorithm_name(config["algorithm"])
    p_tag = payload_tag(config["payload"])

    cover_dir = root / "Cover" / variant
    stego_dir = root / "Stego" / variant / f"{algo}-{p_tag}"
    if not cover_dir.is_dir():
        raise FileNotFoundError(f"Cover directory not found: {cover_dir}")
    if not stego_dir.is_dir():
        raise FileNotFoundError(f"Stego directory not found: {stego_dir}")

    cover_meta_file = cover_dir / "preprocessing_metadata.json"
    if cover_meta_file.is_file():
        cover_backend = normalize_backend_name(json.loads(cover_meta_file.read_text(encoding="utf-8")).get("backend", ""))
        if cover_backend != backend:
            raise ValueError(
                f"Backend conflict: Cover/{variant} was created with '{cover_backend}', "
                f"cannot run under backend='{backend}'."
            )

    gen_meta_file = stego_dir / "generation.json"
    if gen_meta_file.is_file():
        stego_backend = normalize_backend_name(json.loads(gen_meta_file.read_text(encoding="utf-8")).get("backend", ""))
        if stego_backend != backend:
            raise ValueError(
                f"Backend conflict: Stego/{variant}/{algo}-{p_tag} was created with '{stego_backend}', "
                f"cannot run under backend='{backend}'."
            )

    split_csv = _resolve_split_csv(root, config)
    return cover_dir, stego_dir, split_csv


def load_split_records(split_csv: Path, split_mode: str, target_split: str, cv_fold: int = 0) -> list[tuple[int, str]]:
    """Load ``(image_id, filename)`` entries for train/val/test without cross-split group leakage."""
    rows_by_split: dict[str, list[tuple[int, str, str]]] = {"train": [], "val": [], "test": []}
    with split_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, restval="")
        cols = set(reader.fieldnames or [])
        for idx, row in enumerate(reader, 1):
            fn = str(row.get("filename") or "")
            img_id_str = str(row.get("image_id") or "")
            img_id = int(img_id_str) if img_id_str.isdigit() else idx
            gid = str(row.get("group_id") or f"row_{idx}")
            if split_mode == "holdout":
                sp = str(row.get("split") or "")
            elif split_mode == "cv_no_val":
                sp = "test" if int(str(row.get("fold") or "0")) == int(cv_fold) else "train"
            elif split_mode == "cv_with_val":
                col = f"fold_{int(cv_fold)}"
                if col not in cols:
                    raise KeyError(f"Column '{col}' missing in {split_csv}")
                sp = str(row.get(col) or "")
            else:
                raise ValueError(f"Invalid split_mode: {split_mode}")
            if sp not in rows_by_split:
                raise ValueError(f"Unexpected split label '{sp}' in {split_csv}")
            rows_by_split[sp].append((img_id, fn, gid))

    groups_seen = {s: {g for _, _, g in lst} for s, lst in rows_by_split.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = groups_seen[a] & groups_seen[b]
        if overlap:
            raise ValueError(f"Data leakage detected between {a} and {b} in {split_csv}: {list(overlap)[:3]}")

    return [(img_id, fn) for img_id, fn, _ in rows_by_split[target_split]]


def check_dataset(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Verify cover, stego, split consistency, and completeness before starting training."""
    cover_dir, stego_dir, split_csv = resolve_data_paths(config)
    counts: dict[str, int] = {}
    needed_files: set[str] = set()
    targets = ("train", "test") if config["split_mode"] == "cv_no_val" else ("train", "val", "test")
    for sp in targets:
        recs = load_split_records(split_csv, config["split_mode"], sp, int(config["cv_fold"]))
        counts[sp] = len(recs)
        needed_files.update(fn for _, fn in recs)

    rows: list[dict[str, Any]] = []
    for label, folder in (("cover", cover_dir), (f"{config['algorithm']} {payload_tag(config['payload'])}", stego_dir)):
        present = {p.name for p in folder.iterdir()}
        missing = needed_files - present
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing files in {folder}, e.g. {sorted(missing)[:3]}")
        rows.append({"data": label, "backend": config["backend"], "split_csv": split_csv.name, **counts})
    return rows


class PairDataset(Dataset[tuple[torch.Tensor, int]]):
    """Paired Cover/Stego loader with identical deterministic geometric augmentations per epoch."""

    def __init__(self, cover_dir: Path, stego_dir: Path, items: list[tuple[int, str]],
                 *, augment: bool = False, seed: int = 0, limit: int | None = None):
        self.cover_dir = Path(cover_dir)
        self.stego_dir = Path(stego_dir)
        self.items = items[: int(limit)] if limit else list(items)
        self.augment = bool(augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key: int) -> tuple[torch.Tensor, int]:
        epoch, index = divmod(int(key), len(self.items))
        image_id, filename = self.items[index]
        pair = np.stack((read_pgm(self.cover_dir / filename), read_pgm(self.stego_dir / filename)))
        if self.augment:
            rng = np.random.default_rng([self.seed, epoch, int(image_id)])
            pair = np.rot90(pair, int(rng.integers(0, 4)), axes=(1, 2))
            if bool(rng.integers(0, 2)):
                pair = pair[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(pair)).unsqueeze(1), int(image_id)


class PairBatchSampler(Sampler[list[Any]]):
    """Yield shuffled pair indices deterministically per epoch."""

    def __init__(self, count: int, pairs_per_batch: int, *, shuffle: bool, seed: int = 0, drop_last: bool = False):
        self.count = int(count)
        self.pairs = int(pairs_per_batch)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.count // self.pairs if self.drop_last else math.ceil(self.count / self.pairs)

    def __iter__(self) -> Iterator[list[Any]]:
        if self.shuffle:
            gen = torch.Generator().manual_seed(self.seed + 100003 * self.epoch)
            order = torch.randperm(self.count, generator=gen)
        else:
            order = torch.arange(self.count)
        indices: list[Any] = (order + self.epoch * self.count).tolist()
        for idx in range(len(self)):
            yield indices[idx * self.pairs : (idx + 1) * self.pairs]


def make_loader(
    config: dict[str, Any],
    split: str,
    *,
    device: str,
    train: bool = False,
    limit: int | None = None,
    workers: int | None = None,
) -> tuple[DataLoader[tuple[torch.Tensor, int]] | None, PairBatchSampler | None]:
    cover_dir, stego_dir, split_csv = resolve_data_paths(config)
    items = load_split_records(split_csv, config["split_mode"], split, int(config["cv_fold"]))
    if not items:
        return None, None
    data_seed = int(config["seed"]) * 1000 + round(float(config["payload"]) * 1000)
    dataset = PairDataset(cover_dir, stego_dir, items, augment=train, seed=data_seed, limit=limit)
    pairs = config["batch_size"] // 2
    if train and len(dataset) < pairs:
        raise ValueError("Train pair count is smaller than a single batch.")
    sampler = PairBatchSampler(len(dataset), pairs, shuffle=train, seed=data_seed, drop_last=train)
    n_workers = config["workers"] if workers is None else workers
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=n_workers,
        pin_memory=device.startswith("cuda"),
        persistent_workers=n_workers > 0,
    )
    return loader, sampler


def to_device(
    batch: Any, device: str, channels_last: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert ``(P, 2, 1, H, W)`` pairs into ``(2P, 1, H, W)`` float 0..255 with interleaved labels."""
    images, ids = batch
    images = images.to(device, non_blocking=True).flatten(0, 1).float()
    if channels_last and images.ndim == 4:
        images = images.to(memory_format=torch.channels_last)
    labels = torch.arange(images.shape[0], device=device) % 2
    return images, labels, ids.repeat_interleave(2)


# --------------------------------------------------------------------------- #
# Model construction, optimizer, LR schedule, and EMA
# --------------------------------------------------------------------------- #
def build_model(config: dict[str, Any], device: str | None = None) -> TSSStegNet:
    model = TSSStegNet(memory_saver=config.get("memory_saver", "balanced"), **config.get("model", {}))
    return model.to(device) if device else model


def model_from_checkpoint(state: dict[str, Any], device: str | None = None, memory_saver: str = "off") -> TSSStegNet:
    raw_cfg = dict(state.get("model_config", {}))
    filtered = {k: v for k, v in raw_cfg.items() if k in TSSStegNetConfig.DEFAULTS}
    model_cfg: dict[str, Any] = {**TSSStegNetConfig.CHECKPOINT_FALLBACK, **filtered}
    model = TSSStegNet(memory_saver=memory_saver, **model_cfg)
    model.load_state_dict(state["model"])
    return model.to(device) if device else model


def build_optimizer(model: TSSStegNet, config: dict[str, Any]) -> torch.optim.Optimizer:
    """Create configured optimizer (AdamW, Adam, SGD, RAdam, RMSprop) with SRM/GeM LR scaling."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    low_lr: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("srm.conv") or "raw_p" in name:
            low_lr.append(param)
        elif param.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)

    groups: list[dict[str, Any]] = [
        {"params": decay, "weight_decay": float(config["weight_decay"]), "lr_mult": 1.0},
        {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": low_lr, "weight_decay": 0.0, "lr_mult": float(config["srm_lr_mult"])},
    ]
    groups = [g for g in groups if g["params"]]
    opt_name = config["optimizer"]
    lr = float(config["lr"])
    wd = float(config["weight_decay"])
    betas: tuple[float, float] = (float(config["betas"][0]), float(config["betas"][1]))
    if opt_name == "adamw":
        all_cuda = bool(groups) and all(p.is_cuda and p.is_floating_point() for g in groups for p in g["params"])
        if all_cuda:
            try:
                return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=True)
            except (RuntimeError, TypeError):
                pass
        return torch.optim.AdamW(groups, lr=lr, betas=betas)
    if opt_name == "adam":
        return torch.optim.Adam(groups, lr=lr, betas=betas)
    if opt_name == "radam":
        return torch.optim.RAdam(groups, lr=lr, betas=betas)
    if opt_name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=float(config["momentum"]), weight_decay=wd, nesterov=True)
    if opt_name == "rmsprop":
        return torch.optim.RMSprop(groups, lr=lr, momentum=float(config["momentum"]), weight_decay=wd)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


class LRScheduleController:
    """Handles step-wise linear warmup (disabled when 0) and configurable schedulers."""

    def __init__(self, config: dict[str, Any], steps_per_epoch: int):
        self.config = config
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.base_lr = float(config["lr"])
        self.min_lr = float(config["min_lr"])
        self.total_steps = max(1, int(config["epochs"]) * self.steps_per_epoch)
        self.warmup_steps = (
            min(int(config["warmup_epochs"] * self.steps_per_epoch), max(0, self.total_steps - 1))
            if float(config["warmup_epochs"]) > 0
            else 0
        )
        self.plateau_lr = self.base_lr
        self.plateau_best: float | None = None
        self.plateau_bad = 0

    def lr_for_step(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.base_lr * (step + 1) / self.warmup_steps

        kind = self.config["lr_scheduler"]
        if kind == "static":
            return self.base_lr
        if kind == "plateau":
            return max(self.min_lr, self.plateau_lr)

        progress = min(1.0, (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps))
        if kind == "cosine":
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))
        if kind == "linear":
            return self.min_lr + (self.base_lr - self.min_lr) * (1.0 - progress)

        epoch_idx = step // self.steps_per_epoch
        gamma = float(self.config["lr_gamma"])
        if kind == "step":
            decays = epoch_idx // max(1, int(self.config["lr_step_size"]))
            return max(self.min_lr, self.base_lr * (gamma ** decays))
        if kind == "multistep":
            decays = sum(1 for m in self.config["lr_milestones"] if epoch_idx >= m)
            return max(self.min_lr, self.base_lr * (gamma ** decays))
        raise ValueError(f"Unsupported lr_scheduler: {kind}")

    def apply(self, optimizer: torch.optim.Optimizer, step: int) -> float:
        lr = self.lr_for_step(step)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_mult"]
        return lr

    def step_epoch_plateau(self, metric_value: float, minimize: bool = False) -> None:
        if self.config["lr_scheduler"] != "plateau":
            return
        improved = (
            self.plateau_best is None
            or (metric_value < self.plateau_best if minimize else metric_value > self.plateau_best)
        )
        if improved:
            self.plateau_best = metric_value
            self.plateau_bad = 0
        else:
            self.plateau_bad += 1
            if self.plateau_bad >= max(1, int(self.config["plateau_patience"])):
                self.plateau_lr = max(self.min_lr, self.plateau_lr * float(self.config["plateau_factor"]))
                self.plateau_bad = 0

    def state_dict(self) -> dict[str, Any]:
        return {"plateau_lr": self.plateau_lr, "plateau_best": self.plateau_best, "plateau_bad": self.plateau_bad}

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if state:
            self.plateau_lr = float(state.get("plateau_lr", self.base_lr))
            self.plateau_best = state.get("plateau_best")
            self.plateau_bad = int(state.get("plateau_bad", 0))


def load_initial_weights(model: TSSStegNet, source: Path | str) -> dict[str, Any]:
    state = load_checkpoint(source)
    source_norm = state.get("model_config", {}).get("normalization", "batch")
    if source_norm != model.config["normalization"]:
        raise ValueError("Checkpoint normalization differs from configured model.")
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint state_dict mismatch for {source}: missing={missing}, unexpected={unexpected}")
    return {
        "checkpoint": str(source),
        "epoch": state.get("epoch"),
        "algorithm": state.get("config", {}).get("algorithm"),
        "payload": state.get("config", {}).get("payload"),
    }


# --------------------------------------------------------------------------- #
# Metrics & Testing Evaluation (Acc, ROC-AUC, TPR, FPR, TPR@FPR=0.05, P_E)
# --------------------------------------------------------------------------- #
def _tpr_at_fpr_point(fpr: np.ndarray, tpr: np.ndarray, thresholds: np.ndarray, target_fpr: float = 0.05) -> dict[str, float]:
    """Compute exact operating point TPR at FPR <= target_fpr plus linear interpolation."""
    valid = np.flatnonzero(fpr <= target_fpr)
    if len(valid) == 0:
        best_idx = 0
    else:
        max_tpr = np.max(tpr[valid])
        best_cands = valid[np.isclose(tpr[valid], max_tpr)]
        best_idx = int(best_cands[-1])
    interp_tpr = float(np.interp(target_fpr, fpr, tpr))
    return {
        "target_fpr": float(target_fpr),
        "tpr": float(tpr[best_idx]),
        "actual_fpr": float(fpr[best_idx]),
        "threshold": float(thresholds[best_idx]),
        "tpr_interpolated": interp_tpr,
    }


def _fpr_at_fnr_point(fpr: np.ndarray, tpr: np.ndarray, thresholds: np.ndarray, target_fnr: float = 0.05) -> dict[str, float]:
    """Compute lowest FPR achieving FNR <= target_fnr (i.e., TPR >= 1 - target_fnr)."""
    fnr = 1.0 - tpr
    valid = np.flatnonzero(fnr <= target_fnr)
    if len(valid) == 0:
        best_idx = len(fpr) - 1
    else:
        min_fpr = np.min(fpr[valid])
        best_cands = valid[np.isclose(fpr[valid], min_fpr)]
        best_idx = int(best_cands[0])
    return {
        "target_fnr": float(target_fnr),
        "fpr": float(fpr[best_idx]),
        "actual_fnr": float(fnr[best_idx]),
        "threshold": float(thresholds[best_idx]),
    }


def classification_metrics(labels: Any, probabilities: Any, threshold: float = 0.5) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score, roc_curve

    labels_arr = np.asarray(labels, dtype=np.int64)
    probs_arr = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(probs_arr).all():
        raise FloatingPointError("Non-finite prediction probabilities encountered.")
    preds = probs_arr >= threshold
    tn = int(((labels_arr == 0) & ~preds).sum())
    fp = int(((labels_arr == 0) & preds).sum())
    fn = int(((labels_arr == 1) & ~preds).sum())
    tp = int(((labels_arr == 1) & preds).sum())
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    result: dict[str, Any] = {
        "images": int(len(labels_arr)),
        "accuracy": float((tp + tn) / max(1, len(labels_arr))),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "tpr": float(tpr),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "pe": float(0.5 * (fpr + fnr)),
    }
    if len(set(labels_arr.tolist())) < 2:
        result.update(roc_auc=float("nan"), pe_min=float("nan"), pe_threshold=0.5)
        return result

    result["roc_auc"] = float(roc_auc_score(labels_arr, probs_arr))
    fpr_curve, tpr_curve, thresholds = roc_curve(labels_arr, probs_arr, drop_intermediate=False)
    thresholds = np.where(np.isfinite(thresholds), thresholds, np.nextafter(probs_arr.max(), np.inf))
    errors = 0.5 * (fpr_curve + 1.0 - tpr_curve)
    candidates = np.flatnonzero(np.isclose(errors, errors.min(), rtol=0, atol=1e-12))
    best = int(candidates[np.argmin(np.abs(thresholds[candidates] - 0.5))])
    result["pe_min"] = float(errors[best])
    result["pe_threshold"] = float(thresholds[best])
    result["tpr_at_fpr_0_05"] = _tpr_at_fpr_point(fpr_curve, tpr_curve, thresholds, 0.05)
    result["fpr_at_fnr_0_05"] = _fpr_at_fnr_point(fpr_curve, tpr_curve, thresholds, 0.05)
    return result


def logit_metrics(logits: torch.Tensor) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite logits during evaluation.")
    labels = torch.arange(len(logits)) % 2
    probabilities = logits.softmax(dim=1)[:, 1]
    metrics = classification_metrics(labels.numpy(), probabilities.numpy())
    score = logits[:, 1] - logits[:, 0]
    cover = float(score[labels == 0].mean())
    stego = float(score[labels == 1].mean())
    midpoint_abs = float((0.5 * (score[0::2] + score[1::2])).abs().mean()) if len(score) >= 2 else 0.0
    metrics.update(
        ce=float(F.cross_entropy(logits, labels)),
        logit_cover_mean=cover,
        logit_stego_mean=stego,
        logit_delta_mean=stego - cover,
        logit_midpoint_abs_mean=midpoint_abs,
        pair_accuracy=float((score[1::2] > score[0::2]).float().mean()) if len(score) >= 2 else 0.0,
    )
    return metrics, labels, probabilities


def path_metrics(aux_logits: list[torch.Tensor], names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for name, logits in zip(names, aux_logits):
        labels = torch.arange(len(logits)) % 2
        m = classification_metrics(labels.numpy(), logits.softmax(dim=1)[:, 1].numpy())
        result[name] = {
            "roc_auc": float(m["roc_auc"]),
            "best_accuracy": float(1.0 - m["pe_min"]),
            "ce": float(F.cross_entropy(logits, labels)),
        }
    return result


@torch.no_grad()
def evaluate(
    model: TSSStegNet,
    loader: DataLoader[Any],
    device: str,
    amp: bool = True,
    channels_last: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    path_scores: dict[str, list[float]] | None = None,
) -> tuple[dict[str, Any], list[int], list[float], list[int]]:
    """Score a loader; ``path_scores`` (if given) receives each path's auxiliary stego probabilities."""
    model.eval()
    logits_all: list[torch.Tensor] = []
    ids_all: list[torch.Tensor] = []
    aux_all: list[list[torch.Tensor]] = []
    for batch in loader:
        images, _, ids = to_device(batch, device, channels_last=channels_last)
        with _autocast(device, amp, amp_dtype):
            logits, aux = model(images, return_aux=True)
        logits_all.append(logits.float().cpu())
        aux_all.append([a.float().cpu() for a in aux])
        ids_all.append(ids)
    metrics, labels, probabilities = logit_metrics(torch.cat(logits_all))
    p_names = getattr(model, "path_names", PATH_NAMES)
    aux_logits = [torch.cat(parts) for parts in zip(*aux_all)]
    metrics["paths"] = path_metrics(aux_logits, p_names)
    if path_scores is not None:
        path_scores.update({n: a.softmax(dim=1)[:, 1].tolist() for n, a in zip(p_names, aux_logits)})
    return metrics, labels.tolist(), probabilities.tolist(), torch.cat(ids_all).tolist()


def _train_subset(config: dict[str, Any], pairs: int, salt: int) -> tuple[PairDataset, list[int]]:
    cover_dir, stego_dir, split_csv = resolve_data_paths(config)
    items = load_split_records(split_csv, config["split_mode"], "train", int(config["cv_fold"]))
    if config.get("max_train_pairs"):
        items = items[: int(config["max_train_pairs"])]
    dataset = PairDataset(cover_dir, stego_dir, items)
    chooser = torch.Generator().manual_seed(int(config["seed"]) + salt)
    return dataset, torch.randperm(len(dataset), generator=chooser)[: min(len(dataset), int(pairs))].tolist()


@torch.no_grad()
def recalibrate_batchnorm(model: TSSStegNet, config: dict[str, Any], device: str, pairs: int | None = None) -> int:
    n_pairs = int(config["bn_recal_pairs"] if pairs is None else pairs)
    if any(isinstance(m, (BatchRenorm1d, BatchRenorm2d)) for m in model.modules()):
        if n_pairs > 0:
            raise ValueError("Batch Renorm retains EMA statistics; bn_recal_pairs must be 0.")
        return 0
    norms = [
        m for m in model.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))
    ]
    if n_pairs <= 0 or not norms:
        return 0
    dataset, indices = _train_subset(config, n_pairs, 7919)
    batch = config["batch_size"] // 2
    indices = indices[: max(batch, len(indices) // batch * batch)]
    loader = DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=batch, num_workers=0)
    was_training, momenta = model.training, [m.momentum for m in norms]
    model.eval()
    try:
        for mod in norms:
            mod.reset_running_stats()
            mod.momentum = None
            mod.train()
        for item in loader:
            images, _, _ = to_device(item, device)
            with _autocast(device, config["amp"]):
                model(images, return_aux=True)
    finally:
        for mod, mom in zip(norms, momenta):
            mod.momentum = mom
        model.train(was_training)
    return len(indices)


@torch.no_grad()
def score_train_subset(model: TSSStegNet, config: dict[str, Any], device: str) -> dict[str, Any]:
    pairs = int(config["train_eval_pairs"])
    if pairs <= 0:
        return {}
    dataset, indices = _train_subset(config, pairs, 104729)
    loader = DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=config["batch_size"] // 2, num_workers=0)
    model.eval()
    logits_chunks: list[torch.Tensor] = []
    aux_all: list[list[torch.Tensor]] = []
    use_cl = bool(config.get("channels_last", False) and device.startswith("cuda"))
    amp_dtype_t, use_amp_s, _, _ = _resolve_amp_config(device, config["amp"], config.get("amp_dtype", "auto"))
    for item in loader:
        images, _, _ = to_device(item, device, channels_last=use_cl)
        with _autocast(device, use_amp_s, amp_dtype_t):
            main, aux = model(images, return_aux=True)
        logits_chunks.append(main.float().cpu())
        aux_all.append([a.float().cpu() for a in aux])
    logits = torch.cat(logits_chunks)
    shift = 0.0
    if config["calibrate_bias"]:
        shift = float((logits[:, 1] - logits[:, 0]).median())
        correction = torch.tensor([shift / 2.0, -shift / 2.0])
        last_fc = model.head[-1]
        if isinstance(last_fc, torch.nn.Linear) and last_fc.bias is not None:
            last_fc.bias.add_(correction.to(last_fc.bias))
        logits = logits + correction
    metrics, _, _ = logit_metrics(logits)
    p_names = getattr(model, "path_names", PATH_NAMES)
    metrics["paths"] = path_metrics([torch.cat(parts) for parts in zip(*aux_all)], p_names)
    metrics.update(bias_shift=shift, pairs=len(indices))
    return metrics


class WeightEMA:
    """Exponential moving average of trainable weights and floating normalization buffers."""

    def __init__(self, model: TSSStegNet, decay: float):
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {n: p.detach().clone() for n, p in model.named_parameters()}
        self.buffers: dict[str, torch.Tensor] = {n: b.detach().clone() for n, b in model.named_buffers()}
        self._param_names: list[str] = list(self.shadow.keys())
        self._shadow_list: list[torch.Tensor] = [self.shadow[n] for n in self._param_names]
        self._buf_float_names: list[str] = [n for n, b in self.buffers.items() if b.is_floating_point()]
        self._buf_float_list: list[torch.Tensor] = [self.buffers[n] for n in self._buf_float_names]
        self._buf_other_names: list[str] = [n for n, b in self.buffers.items() if not b.is_floating_point()]

    @torch.no_grad()
    def update(self, model: TSSStegNet) -> None:
        self.updates += 1
        alpha = 1.0 - min(self.decay, (1 + self.updates) / (20 + self.updates))
        param_map = dict(model.named_parameters())
        buf_map = dict(model.named_buffers())
        p_vals = [param_map[n].detach() for n in self._param_names]
        if hasattr(torch, "_foreach_lerp_") and p_vals:
            try:
                torch._foreach_lerp_(self._shadow_list, p_vals, alpha)
                if self._buf_float_list:
                    b_vals = [buf_map[n].detach() for n in self._buf_float_names]
                    torch._foreach_lerp_(self._buf_float_list, b_vals, alpha)
                for n in self._buf_other_names:
                    self.buffers[n].copy_(buf_map[n])
                return
            except (RuntimeError, TypeError):
                pass
        for name, param in zip(self._param_names, p_vals):
            self.shadow[name].lerp_(param, alpha)
        for name in self._buf_float_names:
            self.buffers[name].lerp_(buf_map[name].detach(), alpha)
        for name in self._buf_other_names:
            self.buffers[name].copy_(buf_map[name])

    @torch.no_grad()
    def copy_to(self, model: TSSStegNet) -> None:
        for name, param in model.named_parameters():
            param.copy_(self.shadow[name])
        for name, buf in model.named_buffers():
            buf.copy_(self.buffers[name])

    def state_dict(self) -> dict[str, Any]:
        return {"shadow": self.shadow, "buffers": self.buffers, "updates": self.updates}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.updates = int(state["updates"])
        for name, val in state["shadow"].items():
            self.shadow[name].copy_(val)
        for name, val in state.get("buffers", {}).items():
            self.buffers[name].copy_(val)


# --------------------------------------------------------------------------- #
# Training step & reporting
# --------------------------------------------------------------------------- #
def _pair_midpoint_loss(logits: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Smooth-L1 penalty centering paired cover/stego score midpoints around zero."""
    pairs = logits.shape[0] // 2
    if pairs < 1 or logits.shape[0] % 2 != 0:
        return logits.new_zeros(())
    score = logits[:, 1] - logits[:, 0]
    mid = 0.5 * (score[0::2] + score[1::2])
    return F.smooth_l1_loss(mid, torch.zeros_like(mid), beta=float(beta))


def _rel_pair_midpoint_loss(logits: torch.Tensor, tau: float = 0.25, eps: float = 1.0) -> torch.Tensor:
    """Margin-protected relative midpoint penalty preventing margin collapse."""
    pairs = logits.shape[0] // 2
    if pairs < 1 or logits.shape[0] % 2 != 0:
        return logits.new_zeros(())
    score = logits[:, 1] - logits[:, 0]
    s_cover, s_stego = score[0::2], score[1::2]
    mid_abs = (s_cover + s_stego).abs()
    margin_sg = (s_stego - s_cover).abs().detach().clamp_min(float(eps))
    excess = F.relu(mid_abs / margin_sg - float(tau))
    return (excess * excess).mean()


def compute_training_loss(
    logits: torch.Tensor, labels: torch.Tensor, config: dict[str, Any], aux_logits: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    smoothing = float(config.get("label_smoothing", 0.0))
    ce_loss = F.cross_entropy(logits, labels, label_smoothing=smoothing)
    raw_ce = F.cross_entropy(logits.detach(), labels) if smoothing > 0 else ce_loss.detach()
    aux_loss = torch.stack([F.cross_entropy(aux, labels) for aux in aux_logits]).sum()
    total_loss = ce_loss + float(config["aux_weight"]) * aux_loss

    mid_val = logits.new_zeros(())
    mid_w = float(config.get("midpoint_loss_weight", 0.0))
    if mid_w > 0.0:
        beta = float(config.get("midpoint_loss_beta", 1.0))
        mid_main = _pair_midpoint_loss(logits, beta)
        mid_aux = torch.stack([_pair_midpoint_loss(aux, beta) for aux in aux_logits]).mean()
        total_loss = total_loss + mid_w * (mid_main + float(config["aux_weight"]) * mid_aux)
        mid_val = mid_val + mid_main.detach()

    rel_w = float(config.get("rel_midpoint_loss_weight", 0.0))
    if rel_w > 0.0:
        tau = float(config.get("rel_midpoint_tau", 0.25))
        rel_main = _rel_pair_midpoint_loss(logits, tau=tau)
        total_loss = total_loss + rel_w * rel_main
        mid_val = mid_val + rel_main.detach()

    return total_loss, raw_ce, aux_loss.detach() / len(aux_logits), mid_val


def train_one_epoch(
    model: TSSStegNet,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    lr_ctrl: LRScheduleController,
    config: dict[str, Any],
    device: str,
    epoch: int,
    global_step: int,
    ema: WeightEMA | None = None,
    amp_dtype: torch.dtype = torch.float16,
    use_scaler: bool = True,
) -> tuple[dict[str, Any], int]:
    model.train()
    steps = len(loader)
    use_amp = bool(config["amp"] and device.startswith("cuda"))
    use_cl = bool(config.get("channels_last", False) and device.startswith("cuda"))
    params = [p for p in model.parameters() if p.requires_grad]
    clip = float(config["grad_clip"]) if config["grad_clip"] else float("inf")
    loss_sum = torch.zeros((), device=device)
    obj_sum = torch.zeros((), device=device)
    aux_sum = torch.zeros((), device=device)
    mid_sum = torch.zeros((), device=device)
    norm_sum_t = torch.zeros((), device=device, dtype=torch.float64)
    counted_t = torch.zeros((), device=device, dtype=torch.long)
    skipped_t = torch.zeros((), device=device, dtype=torch.long)
    show_mid = (
        float(config.get("midpoint_loss_weight", 0.0)) > 0.0
        or float(config.get("rel_midpoint_loss_weight", 0.0)) > 0.0
    )
    max_skipped = max(10, steps // 4)
    probs: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []

    for step, batch in enumerate(loader):
        lr_ctrl.apply(optimizer, global_step)
        images, labels, _ = to_device(batch, device, channels_last=use_cl)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, use_amp, amp_dtype):
            logits_raw, aux_raw = model(images, return_aux=True)
        logits = logits_raw.float()
        aux_logits = [a.float() for a in aux_raw]
        loss, raw_ce, aux_val, mid_val = compute_training_loss(logits, labels, config, aux_logits)
        if use_scaler and scaler.is_enabled():
            cast(torch.Tensor, scaler.scale(loss)).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, clip)
            is_fin = torch.isfinite(norm)
            norm_sum_t += torch.where(is_fin, norm.double(), norm_sum_t.new_zeros(()))
            counted_t += is_fin.long()
            skipped_t += (~is_fin).long()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, clip)
            is_fin = torch.isfinite(norm)
            norm_sum_t += torch.where(is_fin, norm.double(), norm_sum_t.new_zeros(()))
            counted_t += is_fin.long()
            skipped_t += (~is_fin).long()
            if bool(is_fin.item()):
                optimizer.step()
        if ema is not None:
            ema.update(model)
        global_step += 1
        obj_sum += loss.detach() * len(labels)
        loss_sum += raw_ce * len(labels)
        aux_sum += aux_val * len(labels)
        mid_sum += mid_val * len(labels)
        probs.append(logits.detach().softmax(dim=1)[:, 1])
        labels_all.append(labels)
        if config["log_every"] and (step == 0 or (step + 1) % config["log_every"] == 0 or step + 1 == steps):
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, iter {step + 1}.")
            if int(skipped_t.item()) > max_skipped:
                raise FloatingPointError("Too many skipped non-finite steps; reduce learning rate.")
            mid_txt = f", mid {mid_val.item():.4f}" if show_mid else ""
            print(
                f"  epoch {epoch} | iterasi {step + 1}/{steps} | loss {loss.item():.4f} "
                f"(ce {raw_ce.item():.4f}, ce bantu/jalur {aux_val.item():.4f}{mid_txt}) | "
                f"lr {optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )

    skipped = int(skipped_t.item())
    counted = int(counted_t.item())
    norm_sum = float(norm_sum_t.item())
    if skipped > max_skipped:
        raise FloatingPointError("Too many skipped non-finite steps; reduce learning rate.")
    if not math.isfinite(float(obj_sum.item())):
        raise FloatingPointError(f"Non-finite epoch loss at epoch {epoch}.")

    labels_np = torch.cat(labels_all).cpu().numpy()
    probs_np = torch.cat(probs).cpu().numpy()
    metrics = classification_metrics(labels_np, probs_np)
    metrics.update(
        ce=float(loss_sum) / len(labels_np),
        objective=float(obj_sum) / len(labels_np),
        aux_ce=float(aux_sum) / len(labels_np),
        mid_loss=float(mid_sum) / len(labels_np),
        grad_norm=norm_sum / max(1, counted),
        skipped_steps=skipped,
        amp=use_amp,
        amp_scale=float(scaler.get_scale()) if use_amp else 1.0,
    )
    return metrics, global_step


def _pct(val: Any) -> str:
    return f"{100 * val:.2f}%" if isinstance(val, (int, float)) and math.isfinite(val) else "N/A"


def trend_status(history: list[dict[str, Any]], window: int = 5) -> str:
    if len(history) < 2 * window or not all(row.get("validation") for row in history[-2 * window :]):
        return "Riwayat tren belum cukup"

    def _mean_ce(rows: list[dict[str, Any]], sp: str) -> float:
        return sum(float(r[sp]["ce"]) for r in rows) / len(rows)

    prev, rec = history[-2 * window : -window], history[-window:]
    if _mean_ce(rec, "train") < _mean_ce(prev, "train") and _mean_ce(rec, "validation") > _mean_ce(prev, "validation"):
        return "Indikasi overfitting: CE train turun, CE val naik"
    return "Belum ada divergensi CE jelas (heuristik)"


def _path_lines(val: dict[str, Any], train_eval: dict[str, Any] | None = None) -> list[str]:
    paths = val.get("paths")
    if not paths:
        return []
    parts = [f"{name.capitalize()} AUC {_pct(m['roc_auc'])} (acc* {_pct(m['best_accuracy'])})" for name, m in paths.items()]
    best = max(m["roc_auc"] for m in paths.values())
    lines = [
        f"  • Per jalur    : {' | '.join(parts)}",
        (
            f"                   Gabungan AUC {_pct(val['roc_auc'])} (acc* {_pct(1 - val['pe_min'])}) --> "
            f"{100 * (val['roc_auc'] - best):+.2f}% terhadap jalur terbaik"
        ),
    ]
    train_paths = train_eval.get("paths") if train_eval is not None else None
    if train_eval is not None and train_paths:
        gaps = [
            f"{name.capitalize()} {100 * (train_paths[name]['roc_auc'] - m['roc_auc']):+.2f}%"
            for name, m in paths.items()
            if name in train_paths
        ]
        lines.append(
            f"                   Gap AUC (TR-EVL - VAL): {' | '.join(gaps)} | "
            f"Gabungan {100 * (train_eval['roc_auc'] - val['roc_auc']):+.2f}%"
        )
    return lines


def _regularization_text(config: dict[str, Any], model_config: dict[str, Any] | None = None) -> str:
    raw_mc = model_config or config.get("model", {})
    filtered_mc = {k: v for k, v in raw_mc.items() if k in TSSStegNetConfig.DEFAULTS}
    m = dict(TSSStegNetConfig(**filtered_mc))
    return (
        f"arsitektur {m['architecture']} (content_prior={m['content_prior']}) | "
        f"srm {m['srm_init']}(train={m['srm_trainable']}) | paths {list(m['active_paths'])} bineck={m['use_bineck']} | "
        f"embed {m['embed']}({m['embed_norm']}) | cov_dim {m['cov_dim']} | "
        f"dropout head {m['dropout']:g} ({'paired' if m['paired_dropout'] else 'indep'}) | "
        f"drop_path {m['drop_path']:g} | norm {m['normalization']} | "
        f"CE bantu λ={config.get('aux_weight', 0):g} | mid λ={config.get('midpoint_loss_weight', 0):g} | "
        f"WD {config['weight_decay']:g}"
    )


def format_epoch_report(history: list[dict[str, Any]], config: dict[str, Any], is_best: bool = False) -> str:
    """Format console & text report per epoch matching the TSS-StegNet diagnostic style."""
    entry = history[-1]
    train = entry["train"]
    val = entry.get("validation")
    raw_train_eval = entry.get("train_eval")
    train_eval: dict[str, Any] = dict(raw_train_eval) if isinstance(raw_train_eval, dict) else {}
    raw = entry.get("validation_raw")

    def _fmt_row(name: str, m: dict[str, Any], note: str = "") -> str:
        return f"{name:<6}: CE: {m['ce']:.4f} | Acc@0.5: {_pct(m['accuracy'])} | AUC: {_pct(m['roc_auc'])}{note}"

    ema_on = config.get("ema_decay", 0) > 0
    rows = [_fmt_row("TRAIN", train, "   (online, mode train: normalisasi training + dropout + augmentasi)")]
    if train_eval:
        rows.append(_fmt_row("TR-EVL", train_eval, f"   ({train_eval['pairs']} pasangan train, mode eval, bobot = VAL)"))
    if val:
        rows.append(_fmt_row("VAL", val, "   (bobot EMA)" if ema_on else ""))
    if raw:
        rows.append(_fmt_row("VAL-RW", raw, "   (bobot tanpa EMA, diagnostik)"))

    extra = entry.get("model_state", {})
    secs = entry.get("seconds", {})
    lines = [
        "=" * 100,
        (
            f"[Epoch {entry['epoch']:03d}/{config['epochs']:03d}] | {config['algorithm']} {payload_tag(config['payload'])} | "
            f"LR: {entry['lr']:.2e} | {entry.get('amp_label', 'AMP' if train.get('amp') else 'FP32')} | {MODEL_NAME} ({config.get('backend')})"
        ),
        "-" * 100,
        *rows,
        "-" * 100,
    ]
    if val:
        metric = config["select_metric"]
        val_key = "ce" if metric == "loss" else metric
        best_val = (
            min(r["validation"][val_key] for r in history if r.get("validation"))
            if metric == "loss"
            else max(r["validation"][val_key] for r in history if r.get("validation"))
        )
        if train_eval:
            gap_text = (
                f"Gap generalisasi (TR-EVL - VAL): Acc {100 * (train_eval['accuracy'] - val['accuracy']):+.2f}%, "
                f"AUC {100 * (train_eval['roc_auc'] - val['roc_auc']):+.2f}%"
            )
        else:
            gap_text = f"Acc Gap online = {100 * (train['accuracy'] - val['accuracy']):+.2f}%"
        best_disp = f"{best_val:.4f}" if metric == "loss" else _pct(best_val)
        stopping = entry.get("early_stopping", {})
        if not stopping.get("patience"):
            stop_text = "nonaktif"
        elif not stopping["active"]:
            stop_text = f"DITUNDA; epoch awal dikecualikan: {entry['epoch']}/{stopping['skip_epochs']}"
        else:
            stop_text = (
                f"{'STOP' if stopping['stopped'] else 'AKTIF'}; patience: "
                f"{stopping['bad_epochs']}/{stopping['patience']} | terbaik: "
                f"{best_disp} (epoch {stopping['best_epoch']})"
            )
        lines += [
            "VAL DIAGNOSTICS:",
            *_path_lines(val, train_eval),
            (
                f"  • P_E Min      : {_pct(val['pe_min'])} --> Balanced Acc optimal (val): {_pct(1 - val['pe_min'])} "
                f"(Threshold: {val['pe_threshold']:.4f})"
            ),
            (
                f"  • Confusion@0.5: TN={val['tn']}, FP={val['fp']} (P_FA/FPR: {_pct(val['fpr'])}) | "
                f"FN={val['fn']}, TP={val['tp']} (P_MD/FNR: {_pct(val['fnr'])}) | TPR: {_pct(val.get('tpr', 1 - val['fnr']))}"
            ),
            (
                f"  • Logit r(x)   : Cover Avg: {val['logit_cover_mean']:+.4f} | Stego Avg: {val['logit_stego_mean']:+.4f} | "
                f"Delta Margin (Δr): {val['logit_delta_mean']:+.4f} | Pair Acc: {_pct(val['pair_accuracy'])}"
            ),
            f"  • Status Gap   : {gap_text} ({trend_status(history)})",
            (
                f"  • Checkpoint   : {'[*] TERSIMPAN MODEL TERBAIK' if is_best else '[ ] Best model dipertahankan'} "
                f"(Best Val {metric}: {best_disp})"
            ),
            f"  • Early Stop   : {stop_text}",
        ]
    else:
        lines.append("MODE CV_NO_VAL (OOF): Tanpa validation split, checkpoint disimpan ke last.pt.")

    lines += [
        (
            f"  • Waktu        : {secs.get('total', 0):.1f}s (train {secs.get('train', 0):.1f}s | "
            f"val {secs.get('validation', 0):.1f}s | {entry.get('images_per_sec', 0):.1f} img/s) | "
            f"LR berikutnya: {entry.get('next_lr', 0):.2e}"
        ),
        (
            f"  • Optimasi     : obj {train.get('objective', train['ce']):.4f} "
            f"(CE bantu/jalur {train.get('aux_ce', 0.0):.4f}, mid {train.get('mid_loss', 0.0):.4f}) | "
            f"grad-norm {train['grad_norm']:.3f} | VRAM {entry.get('vram_gb', 0):.2f} GB | "
            f"{entry.get('model_params', 0):,} params | {entry.get('gmac_per_image', 0):.3f} GMAC"
        ),
        f"  • Regularisasi : {_regularization_text(config, entry.get('model_config'))}",
        (
            f"  • Model        : GeM p = {extra.get('gem_p')} | fusi N1={extra.get('fuse1')} | "
            f"N2={extra.get('fuse2')} | gate={extra.get('gate_scale')}"
        ),
        f"  • Normalisasi  : {config.get('model', {}).get('normalization', 'batchrenorm')} | BRN {extra.get('renorm', {})}",
        "=" * 100,
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Epoch log CSV & Publication-grade Plots (Train/ + Testing/)
# --------------------------------------------------------------------------- #
def history_rows(history: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in history:
        raw_val = entry.get("validation")
        val: dict[str, Any] = dict(raw_val) if isinstance(raw_val, dict) else {}
        tr = entry["train"]
        raw_tre = entry.get("train_eval")
        tre: dict[str, Any] = dict(raw_tre) if isinstance(raw_tre, dict) else {}
        raw_secs = entry.get("seconds")
        secs: dict[str, Any] = dict(raw_secs) if isinstance(raw_secs, dict) else {}
        raw_model_state = entry.get("model_state")
        model_state: dict[str, Any] = dict(raw_model_state) if isinstance(raw_model_state, dict) else {}
        raw_renorm = model_state.get("renorm")
        renorm: dict[str, Any] = dict(raw_renorm) if isinstance(raw_renorm, dict) else {}
        limits = renorm.get("limits", [None, None])
        row: dict[str, Any] = {
            "epoch": entry["epoch"],
            "algorithm": config["algorithm"],
            "payload": config["payload"],
            "backend": config["backend"],
            "lr": entry["lr"],
            "total_seconds": secs.get("total"),
            "train_seconds": secs.get("train"),
            "eval_prep_seconds": secs.get("bn_recal"),
            "val_seconds": secs.get("validation"),
            "images_per_sec": entry.get("images_per_sec"),
            "peak_vram_gb": entry.get("vram_gb"),
            "model_params": entry.get("model_params"),
            "inference_params": entry.get("inference_params"),
            "gmac_per_image": entry.get("gmac_per_image"),
            "train_ce": tr.get("ce"),
            "train_accuracy": tr.get("accuracy"),
            "train_roc_auc": tr.get("roc_auc"),
            "train_eval_ce": tre.get("ce"),
            "train_eval_accuracy": tre.get("accuracy"),
            "train_eval_roc_auc": tre.get("roc_auc"),
            "val_ce": val.get("ce"),
            "val_accuracy": val.get("accuracy"),
            "val_roc_auc": val.get("roc_auc"),
            "val_tpr": val.get("tpr"),
            "val_fpr": val.get("fpr"),
            "val_fnr": val.get("fnr"),
            "val_pe": val.get("pe"),
            "val_pe_min": val.get("pe_min"),
            "val_tn": val.get("tn"),
            "val_fp": val.get("fp"),
            "val_fn": val.get("fn"),
            "val_tp": val.get("tp"),
            "val_pair_accuracy": val.get("pair_accuracy"),
            "val_logit_midpoint_abs_mean": val.get("logit_midpoint_abs_mean"),
            "train_objective": tr.get("objective"),
            "train_aux_ce": tr.get("aux_ce"),
            "train_mid_loss": tr.get("mid_loss"),
            "train_grad_norm": tr.get("grad_norm"),
            "renorm_steps": renorm.get("steps"),
            "renorm_r_limit": limits[0] if len(limits) > 0 else None,
            "renorm_d_limit": limits[1] if len(limits) > 1 else None,
        }
        for p_name in PATH_NAMES:
            p_val = (val.get("paths") or {}).get(p_name, {})
            row[f"val_{p_name}_auc"] = p_val.get("roc_auc")
        rows.append(row)
    return rows


def export_epoch_log(train_dir: Path, history: list[dict[str, Any]], config: dict[str, Any]) -> None:
    write_json(train_dir / "history.json", history)
    rows = history_rows(history, config)
    if not rows:
        return
    tmp = train_dir / "epoch_log.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(train_dir / "epoch_log.csv")


def save_train_vs_val_curves(history: list[dict[str, Any]], config: dict[str, Any], out_path: Path) -> None:
    """Save combined 1x3 comparison plot: Train vs Val Loss, Acc, and ROC-AUC."""
    epochs = [row["epoch"] for row in history]
    has_val = any(row.get("validation") for row in history)
    has_tre = any(row.get("train_eval") for row in history)

    fig, axes_2d = plt.subplots(1, 3, figsize=(15.5, 4.6), squeeze=False)
    specs = [
        ("ce", "Loss (Cross-Entropy)", "Cross-Entropy Loss"),
        ("accuracy", "Accuracy @ 0.5", "Accuracy"),
        ("roc_auc", "ROC-AUC", "ROC-AUC"),
    ]
    for ax, (key, title, ylabel) in zip(axes_2d[0], specs):
        ax.plot(epochs, [r["train"].get(key) for r in history], label="Train (online)", linewidth=1.8, alpha=0.8)
        if has_tre:
            ax.plot(
                epochs,
                [(r.get("train_eval") or {}).get(key) for r in history],
                label="Train (eval mode)",
                linestyle="--",
                linewidth=1.5,
            )
        if has_val:
            ax.plot(
                epochs,
                [(r.get("validation") or {}).get(key) for r in history],
                label="Validation (EMA)",
                linewidth=2.0,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        f"{MODEL_NAME} | {config['algorithm']} {payload_tag(config['payload'])} ({str(config.get('backend', 'matlab')).upper()}) | "
        f"{trend_status(history)}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_checkpoint_comparisons(train_dir: Path, config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Compare last.pt, best_acc.pt, best_loss.pt, and best_roc-auc.pt on Acc, ROC-AUC, TPR, FPR, P_E."""
    ckpt_names = ["last.pt", "best_acc.pt", "best_loss.pt", "best_roc-auc.pt"]
    labels = ["last.pt", "best_acc.pt", "best_loss.pt", "best_roc-auc.pt"]
    comparison: dict[str, dict[str, Any]] = {}

    for fname in ckpt_names:
        cpath = train_dir / fname
        if not cpath.is_file():
            continue
        state = load_checkpoint(cpath)
        ep = int(state.get("epoch", 0))
        entry: dict[str, Any] | None = None
        if state.get("history"):
            matches = [r for r in state["history"] if int(r.get("epoch", -1)) == ep]
            entry = matches[-1] if matches else state["history"][-1]
        raw_val = (entry.get("validation") or entry.get("train")) if entry is not None else None
        val: dict[str, Any] = dict(raw_val) if isinstance(raw_val, dict) else {}
        tp, tn, fp, fn = int(val.get("tp", 0)), int(val.get("tn", 0)), int(val.get("fp", 0)), int(val.get("fn", 0))
        tpr = val.get("tpr", tp / max(1, tp + fn))
        fpr = val.get("fpr", fp / max(1, fp + tn))
        pe = val.get("pe", 0.5 * (fpr + fn / max(1, tp + fn)))
        comparison[fname] = {
            "epoch": ep,
            "accuracy": float(val.get("accuracy", 0.0)),
            "roc_auc": float(val.get("roc_auc", 0.0)),
            "tpr": float(tpr),
            "fpr": float(fpr),
            "pe": float(pe),
            "ce": float(val.get("ce", 0.0)),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

    write_json(train_dir / "checkpoints_comparison.json", comparison)
    if not comparison:
        return comparison

    present = [n for n in labels if n in comparison]
    metrics_keys = ["accuracy", "roc_auc", "tpr", "fpr", "pe"]
    metrics_titles = ["Accuracy", "ROC-AUC", "TPR", "FPR", "P_E"]

    # 1. Grouped metric comparison bar plot
    x = np.arange(len(present))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    colors = ["#2563EB", "#059669", "#7C3AED", "#D97706", "#DC2626"]
    for idx, (m_key, m_title, col) in enumerate(zip(metrics_keys, metrics_titles, colors)):
        vals = [comparison[name][m_key] * 100.0 for name in present]
        offset = (idx - 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=m_title, color=col, alpha=0.9)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.6,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=0,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(ep {comparison[n]['epoch']})" for n in present], fontsize=9)
    ax.set_ylim(0, 109)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        f"4-Checkpoint Comparison (Validation) | {config['algorithm']} {payload_tag(config['payload'])}",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=5, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(train_dir / "checkpoints_metrics_comparison.png", dpi=150)
    plt.close(fig)

    # 2. 1x4 Confusion matrix comparison plot
    fig, axes_2d = plt.subplots(1, len(present), figsize=(3.9 * len(present), 3.8), squeeze=False)
    for ax, name in zip(axes_2d[0], present):
        m = comparison[name]
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=np.int64)
        ax.imshow(mat, cmap="Blues")
        thresh = mat.max() / 2.0 if mat.size else 0
        for idx_pair, val_cell in np.ndenumerate(mat):
            i, j = idx_pair[0], idx_pair[1]
            ax.text(j, i, str(val_cell), ha="center", va="center", color="white" if val_cell > thresh else "black", fontsize=10)
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Cover", "Stego"],
            yticklabels=["Cover", "Stego"],
            xlabel="Predicted",
            ylabel="Actual",
        )
        ax.set_title(
            f"{name} (ep {m['epoch']})\nAcc {m['accuracy']*100:.2f}% | AUC {m['roc_auc']*100:.2f}%\n"
            f"TPR {m['tpr']*100:.1f}% | FPR {m['fpr']*100:.1f}% | P_E {m['pe']*100:.2f}%",
            fontsize=8.5,
        )
    fig.tight_layout()
    fig.savefig(train_dir / "checkpoints_confusion_comparison.png", dpi=150)
    plt.close(fig)
    return comparison


def save_test_figures(
    labels: Any, probs: Any, metrics: dict[str, Any], testing_dir: Path, title_prefix: str
) -> None:
    """Save held-out test confusion matrix and ROC curve with TPR@FPR=0.05 marker."""
    from sklearn.metrics import roc_curve

    testing_dir.mkdir(parents=True, exist_ok=True)
    # 1. Confusion matrix
    mat = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    ax.imshow(mat, cmap="Blues")
    for idx_pair, val_cell in np.ndenumerate(mat):
        i, j = idx_pair[0], idx_pair[1]
        ax.text(j, i, str(val_cell), ha="center", va="center", color="white" if val_cell > mat.max() / 2 else "black", fontsize=11)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Cover", "Stego"],
        yticklabels=["Cover", "Stego"],
        xlabel="Predicted",
        ylabel="Actual",
        title=(
            f"{title_prefix}\nAcc {metrics['accuracy']*100:.2f}% | AUC {metrics['roc_auc']*100:.2f}% | "
            f"P_E {metrics['pe']*100:.2f}%"
        ),
    )
    fig.tight_layout()
    fig.savefig(testing_dir / "test_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. ROC Curve
    fpr_c, tpr_c, _ = roc_curve(np.asarray(labels, dtype=np.int64), np.asarray(probs, dtype=np.float64), drop_intermediate=False)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot(fpr_c, tpr_c, linewidth=2.0, label=f"ROC (AUC = {metrics['roc_auc']*100:.2f}%)")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.6)
    pt = metrics.get("tpr_at_fpr_0_05")
    if pt:
        ax.axvline(0.05, color="#D97706", linestyle=":", alpha=0.8)
        ax.scatter([pt["actual_fpr"]], [pt["tpr"]], color="#DC2626", zorder=5,
                   label=f"TPR@FPR=0.05: {pt['tpr']*100:.2f}%")
    ax.set_xlabel("False Positive Rate (FPR / P_FA)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title(f"ROC Curve | {title_prefix}")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(testing_dir / "test_roc_curve.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Early stopping & Experiment folder management
# --------------------------------------------------------------------------- #
class EarlyStopping:
    """Stop when selected validation metric fails to improve for ``patience`` epochs.

    ``patience == 0`` disables early stopping. ``skip_epochs == 0`` activates immediately.
    """

    def __init__(self, patience: int, skip_epochs: int, minimize: bool = False, state: dict[str, Any] | None = None):
        self.patience = int(patience)
        self.skip_epochs = int(skip_epochs)
        self.minimize = bool(minimize)
        default_state: dict[str, Any] = {"best": None, "best_epoch": None, "bad_epochs": 0, "stopped": False}
        self.state: dict[str, Any] = dict(state) if state is not None else default_state

    def update(self, epoch: int, value: float) -> dict[str, Any]:
        st = self.state
        active = self.patience > 0 and epoch > self.skip_epochs
        if active:
            improved = st["best"] is None or (value < st["best"] if self.minimize else value > st["best"])
            if improved:
                st.update(best=value, best_epoch=epoch, bad_epochs=0)
            else:
                st["bad_epochs"] += 1
            st["stopped"] = st["bad_epochs"] >= self.patience
        return {**st, "active": active, "patience": self.patience, "skip_epochs": self.skip_epochs}


def _comparable(config: dict[str, Any]) -> dict[str, Any]:
    data = json.loads(
        json.dumps({k: v for k, v in config.items() if k not in VOLATILE_KEYS and k not in RETIRED_KEYS}, default=str)
    )
    data.setdefault("midpoint_loss_weight", 0.0)
    data.setdefault("midpoint_loss_beta", 1.0)
    data.setdefault("rel_midpoint_loss_weight", 0.0)
    data.setdefault("rel_midpoint_tau", 0.25)
    model_cfg = data.get("model")
    if isinstance(model_cfg, dict):
        if model_cfg.get("srm_init") == "faclnet":
            model_cfg["srm_init"] = "srm"
        data["model"] = {k: v for k, v in model_cfg.items() if k in TSSStegNetConfig.DEFAULTS}
        for k, v in TSSStegNetConfig.CHECKPOINT_FALLBACK.items():
            if k not in ("embed_norm", "normalization"):
                data["model"].setdefault(k, v)
    return data


def resolve_experiment_dir(config: dict[str, Any], base_result_root: Path | None = None) -> Path:
    """Resolve ``Result/TSS-StegNet-<Algo>-<Payload>-<Seed> <Backend>-<Config N>``."""
    root = Path(base_result_root or config.get("result_root") or (repo_root_from_here() / "Result"))
    root.mkdir(parents=True, exist_ok=True)
    prefix = (
        f"TSS-StegNet-{normalize_algorithm_name(config['algorithm'])}-{payload_tag(config['payload'])}-"
        f"{int(config['seed'])} {backend_title(config['backend'])}"
    )

    cfg_name = str(config.get("config_name", "auto")).strip()
    action = str(config.get("existing_action", "continue")).lower()

    if cfg_name != "auto":
        target = root / f"{prefix}-{cfg_name}"
        if (target / "Train" / "last.pt").is_file():
            if action == "restart":
                shutil.rmtree(target / "Train", ignore_errors=True)
                shutil.rmtree(target / "Testing", ignore_errors=True)
            elif action == "new_config":
                n = 2
                while (root / f"{prefix}-{cfg_name} ({n})").exists():
                    n += 1
                target = root / f"{prefix}-{cfg_name} ({n})"
            elif action == "ask":
                ans = input(
                    f"Experiment folder already exists: {target.name}. "
                    "[c]ontinue / [r]estart / [n]ew config? "
                ).strip().lower()
                if ans.startswith("r"):
                    shutil.rmtree(target / "Train", ignore_errors=True)
                    shutil.rmtree(target / "Testing", ignore_errors=True)
                elif ans.startswith("n"):
                    n = 1
                    while (root / f"{prefix}-Config {n}").exists():
                        n += 1
                    target = root / f"{prefix}-Config {n}"
        return target

    # Auto Config N indexing
    idx = 1
    while True:
        cand = root / f"{prefix}-Config {idx}"
        last_pt = cand / "Train" / "last.pt"
        if not last_pt.is_file():
            return cand
        saved = load_checkpoint(last_pt).get("config", {})
        if _comparable(saved) == _comparable(config):
            if action == "restart":
                shutil.rmtree(cand / "Train", ignore_errors=True)
                shutil.rmtree(cand / "Testing", ignore_errors=True)
                return cand
            if action == "new_config":
                idx += 1
                continue
            if action == "ask":
                ans = input(
                    f"Matching experiment found: {cand.name}. "
                    "[c]ontinue / [r]estart / [n]ew Config? "
                ).strip().lower()
                if ans.startswith("r"):
                    shutil.rmtree(cand / "Train", ignore_errors=True)
                    shutil.rmtree(cand / "Testing", ignore_errors=True)
                elif ans.startswith("n"):
                    idx += 1
                    continue
            return cand
        idx += 1


# --------------------------------------------------------------------------- #
# Single-stage, Curriculum, and Cross-Validation Training
# --------------------------------------------------------------------------- #
def _selected_checkpoint_file(select_metric: str) -> str:
    return {"roc_auc": "best_roc-auc.pt", "accuracy": "best_acc.pt", "loss": "best_loss.pt"}.get(
        select_metric, "best_roc-auc.pt"
    )


def run_stage(config: dict[str, Any], out_dir: Path | str | None = None, on_epoch: Any = None) -> dict[str, Any]:
    """Train or resume a single TSS-StegNet experiment inside ``<out_dir>/Train/``."""
    config = make_config(**config)
    exp_dir = Path(out_dir) if out_dir is not None else resolve_experiment_dir(config)
    train_dir = exp_dir / "Train"
    device = resolve_device(config["device"])
    setup_runtime()

    last_path = train_dir / "last.pt"
    state: dict[str, Any] | None = None
    if last_path.is_file():
        state = load_checkpoint(last_path)
        # Checked before reusing finished runs too, so results of another architecture are never relabelled.
        if _comparable(state["config"]) != _comparable(config):
            raise ValueError(
                f"Existing checkpoint in {train_dir} has a different configuration or architecture. "
                "Use another output folder, existing_action='restart', or 'new_config'."
            )
        if state.get("finished"):
            print(f"[INFO] Training already complete ({state.get('stop_reason')}); reusing: {exp_dir}", flush=True)
            return stage_summary(exp_dir)

    train_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config["seed"])

    use_cl = bool(config.get("channels_last", False) and device.startswith("cuda"))
    model = build_model(config, device)
    eval_model = build_model(config, device)
    if use_cl:
        model = model.to(memory_format=torch.channels_last)
        eval_model = eval_model.to(memory_format=torch.channels_last)
    optimizer = build_optimizer(model, config)
    amp_dtype_t, use_amp, use_scaler, amp_label = _resolve_amp_config(
        device, config["amp"], config.get("amp_dtype", "auto")
    )
    scaler = _grad_scaler(use_scaler)

    train_loader, train_sampler = make_loader(
        config, "train", device=device, train=True, limit=config["max_train_pairs"]
    )
    if train_loader is None or train_sampler is None:
        raise ValueError("No training pairs found in selected split.")
    val_workers = min(2, int(config["workers"])) if int(config["workers"]) > 0 else 0
    val_loader, val_sampler = make_loader(config, "val", device=device, limit=config["max_eval_pairs"], workers=val_workers)
    steps = len(train_loader)
    lr_ctrl = LRScheduleController(config, steps)

    minimize_metric = config["select_metric"] == "loss"
    stopper = EarlyStopping(
        config["early_stopping_patience"], config["early_stopping_skip_epochs"], minimize=minimize_metric
    )
    history: list[dict[str, Any]] = []
    global_step = 0
    start_epoch = 1
    best: dict[str, dict[str, Any] | None] = {"roc_auc": None, "accuracy": None, "loss": None}

    if state is not None:
        model.load_state_dict(state["train_model"])
        optimizer.load_state_dict(state["optimizer"])
        if use_scaler and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        lr_ctrl.load_state_dict(state.get("lr_ctrl"))
        history = state["history"]
        global_step = state["global_step"]
        best = state.get("best", best)
        stopper.state = state["early_stopping"]
        start_epoch = int(state["epoch"]) + 1
        print(f"RESUME from epoch {state['epoch']} -> epoch {start_epoch}/{config['epochs']}", flush=True)
    elif config.get("init_from"):
        info = load_initial_weights(model, config["init_from"])
        print(f"Transferred initial weights from {info['checkpoint']} (epoch {info['epoch']})", flush=True)

    train_pairs = train_sampler.count
    renorm_steps = max(1, train_pairs // (config["batch_size"] // 2))
    model.configure_renorm(
        round(config["renorm_warmup_epochs"] * renorm_steps),
        round(config["renorm_ramp_epochs"] * renorm_steps),
    )

    ema = WeightEMA(model, config["ema_decay"]) if config["ema_decay"] > 0 else None
    if ema is not None and state is not None and state.get("ema") is not None:
        ema.load_state_dict(state["ema"])

    model_params = count_parameters(model, trainable_only=False)
    inf_params = inference_parameters(model)
    gmac_per_image = estimate_gmacs(model)
    device_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    write_json(
        train_dir / "config.json",
        {
            **config,
            "experiment_dir": str(exp_dir),
            "model_parameters": model_params,
            "inference_parameters": inf_params,
            "gmac_per_image": round(gmac_per_image, 4),
            "device_name": device_name,
        },
    )

    def evaluate_weights(averaged: bool) -> tuple[dict[str, Any], dict[str, Any] | None, float]:
        eval_model.load_state_dict(model.state_dict())
        if averaged and ema is not None:
            ema.copy_to(eval_model)
        recalibrate_batchnorm(eval_model, config, device)
        train_eval = score_train_subset(eval_model, config, device)
        prep_time = time.time()
        val_metrics: dict[str, Any] | None = None
        if val_loader is not None:
            val_metrics, _, _, _ = evaluate(
                eval_model, val_loader, device, use_amp, channels_last=use_cl, amp_dtype=amp_dtype_t
            )
        return train_eval, val_metrics, prep_time

    print(
        f"{MODEL_NAME} | {config['algorithm']} {payload_tag(config['payload'])} | "
        f"paths={list(model.active_paths)} bineck={model.use_bineck} | {amp_label} | CL={use_cl} | "
        f"{train_pairs} train pairs"
        + (f", {val_sampler.count} val pairs" if val_loader is not None and val_sampler is not None else " (no val / OOF)")
        + f" | {steps} iter/epoch | {device_name} | {model_params:,} params | {gmac_per_image:.3f} GMAC",
        flush=True,
    )

    stop_reason = "epoch maksimum tercapai"
    try:
        for epoch in range(start_epoch, config["epochs"] + 1):
            t_start = time.time()
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            train_sampler.set_epoch(epoch)
            lr_used = lr_ctrl.lr_for_step(global_step)
            train_metrics, global_step = train_one_epoch(
                model, train_loader, optimizer, scaler, lr_ctrl, config, device, epoch, global_step, ema,
                amp_dtype=amp_dtype_t, use_scaler=use_scaler,
            )
            t_train = time.time()
            raw_metrics: dict[str, Any] | None = None
            if val_loader is not None and config["validate_raw_weights"] and ema is not None:
                _, raw_metrics, _ = evaluate_weights(False)
            t_diag = time.time()
            train_eval, val_metrics, t_prep = evaluate_weights(ema is not None)
            t_end = time.time()

            total_s = max(1e-6, t_end - t_start)
            train_s = max(1e-6, t_train - t_start)
            entry: dict[str, Any] = {
                "epoch": epoch,
                "lr": lr_used,
                "next_lr": lr_ctrl.lr_for_step(global_step),
                "train": train_metrics,
                "train_eval": train_eval,
                "validation": val_metrics,
                "validation_raw": raw_metrics,
                "seconds": {
                    "total": total_s,
                    "train": train_s,
                    "bn_recal": t_prep - t_diag,
                    "validation": t_end - t_prep,
                },
                "images_per_sec": (2 * train_pairs) / train_s,
                "vram_gb": torch.cuda.max_memory_allocated() / (2**30) if device.startswith("cuda") else 0.0,
                "model_params": model_params,
                "inference_params": inf_params,
                "gmac_per_image": round(gmac_per_image, 4),
                "model_state": eval_model.diagnostics(),
                "model_config": dict(model.config),
                "amp_label": amp_label,
            }

            is_best = False
            improved: list[str] = []
            if val_metrics is not None:
                sel_val = val_metrics["ce"] if config["select_metric"] == "loss" else val_metrics[config["select_metric"]]
                lr_ctrl.step_epoch_plateau(sel_val, minimize=minimize_metric)
                entry["early_stopping"] = stopper.update(epoch, sel_val)

                for metric, val_k, cmp_min in (
                    ("roc_auc", "roc_auc", False),
                    ("accuracy", "accuracy", False),
                    ("loss", "ce", True),
                ):
                    cur_v = val_metrics[val_k]
                    prev_b = best.get(metric)
                    if prev_b is None or (cur_v < prev_b["value"] if cmp_min else cur_v > prev_b["value"]):
                        best[metric] = {"value": float(cur_v), "epoch": epoch}
                        improved.append(metric)
                is_best = config["select_metric"] in improved
                is_last = epoch == config["epochs"] or entry["early_stopping"]["stopped"]
                if entry["early_stopping"]["stopped"]:
                    stop_reason = (
                        f"early stopping: {config['select_metric']} validasi tidak membaik "
                        f"{stopper.patience} epoch"
                    )
            else:
                entry["early_stopping"] = {"active": False, "patience": 0, "stopped": False}
                is_last = epoch == config["epochs"]

            history.append(entry)
            checkpoint: dict[str, Any] = {
                "model": eval_model.state_dict(),
                "model_config": model.config,
                "config": config,
                "epoch": epoch,
                "history": history,
                "best": best,
                "global_step": global_step,
                "val_threshold": val_metrics["pe_threshold"] if val_metrics else 0.5,
            }
            if val_metrics is not None:
                for metric, fname in (
                    ("roc_auc", "best_roc-auc.pt"),
                    ("accuracy", "best_acc.pt"),
                    ("loss", "best_loss.pt"),
                ):
                    if metric in improved:
                        save_checkpoint(train_dir / fname, checkpoint)

            save_checkpoint(
                last_path,
                {
                    **checkpoint,
                    "train_model": model.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None,
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if use_scaler else {},
                    "lr_ctrl": lr_ctrl.state_dict(),
                    "early_stopping": stopper.state,
                    "finished": is_last,
                    "stop_reason": stop_reason if is_last else None,
                },
            )
            export_epoch_log(train_dir, history, config)
            report = format_epoch_report(history, config, is_best)
            _print(report)
            (train_dir / "epoch_report.txt").write_text(report + "\n", encoding="utf-8")
            if on_epoch is not None:
                on_epoch(exp_dir, history, config)
            if entry["early_stopping"]["stopped"]:
                break
    except KeyboardInterrupt:
        print(f"\n[PAUSED] Training interrupted cleanly. Resume later from: {last_path}", flush=True)
        raise
    finally:
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    finalize_training_outputs(exp_dir)
    return stage_summary(exp_dir)


def finalize_training_outputs(exp_dir: Path | str) -> dict[str, dict[str, Any]]:
    """Generate final training reports, combined curves, and 4-checkpoint comparison figures."""
    exp_dir = Path(exp_dir)
    train_dir = exp_dir / "Train"
    last = load_checkpoint(train_dir / "last.pt")
    config = last["config"]
    history = last["history"]

    save_train_vs_val_curves(history, config, train_dir / "train_vs_val_curves.png")
    comparison = generate_checkpoint_comparisons(train_dir, config)

    sel_file = _selected_checkpoint_file(config["select_metric"])
    sel_ckpt = train_dir / sel_file if (train_dir / sel_file).is_file() else train_dir / "last.pt"
    sel_state = load_checkpoint(sel_ckpt)
    best_report = format_epoch_report(sel_state["history"], config, is_best=True)
    (train_dir / "best_report.txt").write_text(best_report + "\n", encoding="utf-8")
    return comparison


def stage_summary(exp_dir: Path | str) -> dict[str, Any]:
    exp_dir = Path(exp_dir)
    train_dir = exp_dir / "Train"
    last = load_checkpoint(train_dir / "last.pt")
    config = last["config"]
    sel_file = _selected_checkpoint_file(config["select_metric"])
    ckpt_path = train_dir / sel_file if (train_dir / sel_file).is_file() else train_dir / "last.pt"
    sel = load_checkpoint(ckpt_path)
    entry = sel["history"][-1]
    return {
        "experiment_dir": str(exp_dir),
        "algorithm": config["algorithm"],
        "payload": config["payload"],
        "backend": config.get("backend", "matlab"),
        "checkpoint": str(ckpt_path),
        "best_epoch": sel["epoch"],
        "last_epoch": last["epoch"],
        "stop_reason": last.get("stop_reason"),
        "finished": bool(last.get("finished", False)),
        "train": entry["train"],
        "validation": entry.get("validation"),
        "minutes": sum(r["seconds"]["total"] for r in last["history"]) / 60.0,
    }


def run_curriculum(
    base_config: dict[str, Any], stages: list[dict[str, Any]], *, result_root: Path | None = None
) -> list[dict[str, Any]]:
    """Run ordered curriculum stages (each inheriting the previous stage's selected checkpoint)."""
    if not stages:
        raise ValueError("Curriculum stages list cannot be empty.")
    results: list[dict[str, Any]] = []
    prev_ckpt = base_config.get("init_from")
    for idx, stage in enumerate(stages, 1):
        stage_cfg = make_config(**{**base_config, **stage, "init_from": prev_ckpt})
        exp_dir = resolve_experiment_dir(stage_cfg, result_root)
        _print(
            f"\n{'#' * 100}\n# CURRICULUM STAGE {idx}/{len(stages)} | "
            f"{stage_cfg['algorithm']} {payload_tag(stage_cfg['payload'])} | init_from={prev_ckpt}\n{'#' * 100}"
        )
        res = run_stage(stage_cfg, exp_dir)
        results.append(res)
        prev_ckpt = res["checkpoint"]
    return results


def run_cv(
    base_config: dict[str, Any],
    *,
    folds: int = 5,
    with_val: bool = False,
    checkpoint_selection: str = "auto",
    result_root: Path | None = None,
) -> dict[str, Any]:
    """Execute n-fold cross-validation and aggregate Out-Of-Fold (OOF) test metrics."""
    mode = "cv_with_val" if with_val else "cv_no_val"
    fold_results: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    base_cfg_name = str(base_config.get("config_name", "auto"))
    if base_cfg_name == "auto":
        base_cfg_name = "Config 1"

    for f in range(folds):
        fold_cfg = make_config(
            **{
                **base_config,
                "split_mode": mode,
                "cv_fold": f,
                "cv_folds": folds,
                "config_name": f"{base_cfg_name}-Fold {f}",
            }
        )
        exp_dir = resolve_experiment_dir(fold_cfg, result_root)
        summary = run_stage(fold_cfg, exp_dir)
        test_res = test_checkpoint(exp_dir, checkpoint_selection=checkpoint_selection, overwrite=True)
        fold_results.append({"fold": f, "train": summary, "testing": test_res})

        with (exp_dir / "Testing" / "predictions.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream, restval=""):
                oof_rows.append({"fold": f, **row})

    oof_labels = [int(r["label"]) for r in oof_rows]
    oof_probs = [float(r["probability_stego"]) for r in oof_rows]
    oof_metrics = classification_metrics(oof_labels, oof_probs)
    oof_dir = Path(result_root or base_config.get("result_root") or repo_root_from_here() / "Result") / (
        f"TSS-StegNet-{normalize_algorithm_name(base_config['algorithm'])}-{payload_tag(base_config['payload'])}-"
        f"{int(base_config.get('seed', 2026))} {backend_title(base_config.get('backend', 'matlab'))}-{base_cfg_name}-OOF"
    )
    oof_dir.mkdir(parents=True, exist_ok=True)
    with (oof_dir / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["fold", "image_id", "filename", "label", "probability_stego"])
        writer.writeheader()
        writer.writerows(oof_rows)
    write_json(oof_dir / "oof_metrics.json", {"mode": mode, "folds": folds, "oof_metrics": oof_metrics})
    return {"oof_dir": str(oof_dir), "oof_metrics": oof_metrics, "folds": fold_results}


# --------------------------------------------------------------------------- #
# Testing & Single-Image Inference
# --------------------------------------------------------------------------- #
def resolve_checkpoint_path(exp_or_ckpt: Path | str, checkpoint_selection: str = "auto") -> tuple[Path, Path]:
    """Return ``(experiment_dir, checkpoint_path)`` supporting Auto and Manual selections."""
    path = Path(exp_or_ckpt)
    if path.is_file():
        exp_dir = path.parent.parent if path.parent.name == "Train" else path.parent
        return exp_dir, path

    train_dir = path / "Train"
    sel = str(checkpoint_selection).strip().lower()
    if sel == "auto":
        last = load_checkpoint(train_dir / "last.pt")
        pref = _selected_checkpoint_file(last["config"].get("select_metric", "roc_auc"))
        cand = train_dir / pref
        return path, cand if cand.is_file() else (train_dir / "last.pt")

    alias = {
        "last": "last.pt",
        "last.pt": "last.pt",
        "best_acc": "best_acc.pt",
        "best_acc.pt": "best_acc.pt",
        "best_loss": "best_loss.pt",
        "best_loss.pt": "best_loss.pt",
        "best_roc-auc": "best_roc-auc.pt",
        "best_roc-auc.pt": "best_roc-auc.pt",
        "best_auc.pt": "best_roc-auc.pt",
    }
    fname = alias.get(sel, checkpoint_selection)
    cand = train_dir / fname
    if not cand.is_file():
        raise FileNotFoundError(f"Requested checkpoint '{fname}' not found in {train_dir}")
    return path, cand


def test_checkpoint(
    exp_or_ckpt: Path | str,
    *,
    checkpoint_selection: str = "auto",
    dataset_root: Path | str | None = None,
    algorithm: str | None = None,
    payload: float | None = None,
    device: str = "auto",
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Evaluate a trained TSS-StegNet checkpoint on held-out test pairs into ``Testing/``."""
    exp_dir, ckpt_path = resolve_checkpoint_path(exp_or_ckpt, checkpoint_selection)
    testing_dir = exp_dir / "Testing"
    metrics_json = testing_dir / "test_metrics.json"
    if metrics_json.is_file() and not overwrite:
        return json.loads(metrics_json.read_text(encoding="utf-8"))

    state = load_checkpoint(ckpt_path)
    src_cfg = state["config"]
    eval_cfg = make_config(
        **{
            **src_cfg,
            "dataset_root": dataset_root or src_cfg.get("dataset_root"),
            "algorithm": algorithm or src_cfg["algorithm"],
            "payload": src_cfg["payload"] if payload is None else payload,
        }
    )

    dev = resolve_device(device)
    setup_runtime()
    model = model_from_checkpoint(state, dev, memory_saver="off")
    loader, test_sampler = make_loader(eval_cfg, "test", device=dev, limit=limit, workers=0)
    if loader is None or test_sampler is None:
        raise ValueError("No test records found in selected split.")

    amp_dtype_t, use_amp_t, _, _ = _resolve_amp_config(dev, eval_cfg["amp"], eval_cfg.get("amp_dtype", "auto"))
    use_cl_t = bool(eval_cfg.get("channels_last", False) and dev.startswith("cuda"))
    if use_cl_t:
        model = model.to(memory_format=torch.channels_last)
    path_scores: dict[str, list[float]] = {}
    metrics, labels, probs, ids = evaluate(
        model, loader, dev, use_amp_t, channels_last=use_cl_t, amp_dtype=amp_dtype_t, path_scores=path_scores
    )
    val_thr = float(state.get("val_threshold", 0.5))
    at_val_thr = classification_metrics(labels, probs, threshold=val_thr)

    _cover_dir, _stego_dir, split_csv = resolve_data_paths(eval_cfg)
    items = load_split_records(split_csv, eval_cfg["split_mode"], "test", int(eval_cfg["cv_fold"]))
    id_to_name = {int(i): fn for i, fn in items}

    report: dict[str, Any] = {
        "model": MODEL_NAME,
        "checkpoint": str(ckpt_path),
        "checkpoint_selection": checkpoint_selection,
        "selected_epoch": int(state["epoch"]),
        "backend": eval_cfg["backend"],
        "dataset_variant": eval_cfg["dataset_variant"],
        "source_algorithm": normalize_algorithm_name(src_cfg["algorithm"]),
        "source_payload": float(src_cfg["payload"]),
        "algorithm": eval_cfg["algorithm"],
        "payload": eval_cfg["payload"],
        "pairs": test_sampler.count,
        "threshold_0_5": metrics,
        "tpr_at_fpr_0_05": metrics.get("tpr_at_fpr_0_05"),
        "fpr_at_fnr_0_05": metrics.get("fpr_at_fnr_0_05"),
        "validation_threshold": {
            "threshold": val_thr,
            **{k: at_val_thr[k] for k in ("accuracy", "tpr", "fpr", "fnr", "pe")},
        },
        "note": "Threshold 0.5 is primary reported operating point; ROC-AUC and TPR@FPR=0.05 use test scores without test-set calibration.",
    }

    testing_dir.mkdir(parents=True, exist_ok=True)
    write_json(metrics_json, report)
    with (testing_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "filename", "label", "probability_stego", *(f"aux_{n}" for n in path_scores)])
        for img_id, lbl, pr, *aux in zip(ids, labels, probs, *path_scores.values()):
            writer.writerow([img_id, id_to_name.get(int(img_id), f"{img_id}.pgm"), lbl, pr, *aux])

    save_test_figures(
        labels,
        probs,
        metrics,
        testing_dir,
        f"{MODEL_NAME} Test | {eval_cfg['algorithm']} {payload_tag(eval_cfg['payload'])} ({ckpt_path.name})",
    )
    return report


@torch.no_grad()
def predict_single_image(checkpoint: Path | str, image_path: Path | str, device: str = "auto") -> dict[str, Any]:
    """Predict cover/stego probability for a single image file (grayscale PGM/PNG)."""
    dev = resolve_device(device)
    state = load_checkpoint(checkpoint)
    model = model_from_checkpoint(state, dev, memory_saver="off").eval()
    pixels = torch.from_numpy(np.array(read_pgm(image_path))).float()[None, None].to(dev)
    logits = cast(torch.Tensor, model(pixels)).float().cpu()
    probs = logits.softmax(dim=1)[0]
    p_stego = float(probs[1])
    return {
        "image": str(image_path),
        "prediction": "Stego" if p_stego >= 0.5 else "Cover",
        "probability_cover": float(probs[0]),
        "probability_stego": p_stego,
        "logit_cover": float(logits[0, 0]),
        "logit_stego": float(logits[0, 1]),
    }
