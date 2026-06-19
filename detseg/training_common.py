"""Shared helpers for P1 training entry points."""

from __future__ import annotations

from dataclasses import dataclass
import pathlib
import sys
from typing import Any, Callable

import torch
import yaml


WANDB_PROJECT = "Detection_benchmark"


def load_dataset_class_names(data_dir: str, fallback_names: list[str]) -> list[str]:
    """Load class names from ``dataset.yaml`` or return ``fallback_names``."""
    yaml_path = pathlib.Path(data_dir) / "dataset.yaml"
    if not yaml_path.is_file():
        return list(fallback_names)
    with yaml_path.open("r") as f:
        meta = yaml.safe_load(f) or {}
    names = meta.get("names")
    if not isinstance(names, list) or not names:
        return list(fallback_names)
    class_names = [str(name) for name in names]
    nc = meta.get("nc")
    if nc is not None and int(nc) != len(class_names):
        raise ValueError(
            f"dataset.yaml nc={nc} but names has {len(class_names)} entries"
        )
    return class_names


@dataclass(frozen=True)
class OptimizerConfig:
    optimizer: str
    lr: float
    weight_decay: float
    momentum: float = 0.9
    lr_cnn: float | None = None
    lr_transformer: float | None = None


@dataclass(frozen=True)
class SchedulerConfig:
    scheduler: str
    epochs: int
    lr_warmup_epochs: int = 0


def optimizer_config_from_args(args: Any) -> OptimizerConfig:
    return OptimizerConfig(
        optimizer=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=getattr(args, "momentum", 0.9),
        lr_cnn=getattr(args, "lr_cnn", None),
        lr_transformer=getattr(args, "lr_transformer", None),
    )


def scheduler_config_from_args(args: Any) -> SchedulerConfig:
    return SchedulerConfig(
        scheduler=args.scheduler,
        epochs=args.epochs,
        lr_warmup_epochs=getattr(args, "lr_warmup_epochs", 0),
    )


def make_optimizer(model: torch.nn.Module, cfg: OptimizerConfig):
    """Create an optimizer, including optional CNN/transformer LR groups."""
    use_family = (cfg.lr_cnn is not None) or (cfg.lr_transformer is not None)
    if use_family:
        from detseg.training_policies import family_lr_groups

        lr_cnn = cfg.lr_cnn if cfg.lr_cnn is not None else cfg.lr
        lr_tr = (
            cfg.lr_transformer
            if cfg.lr_transformer is not None
            else max(cfg.lr / 20.0, 1e-5)
        )
        groups = family_lr_groups(
            model, lr_cnn=lr_cnn, lr_transformer=lr_tr,
            weight_decay=cfg.weight_decay,
        )
        if cfg.optimizer == "adam":
            return torch.optim.Adam(groups, lr=lr_cnn)
        if cfg.optimizer == "adamw":
            return torch.optim.AdamW(groups, lr=lr_cnn)
        if cfg.optimizer == "sgd":
            return torch.optim.SGD(groups, lr=lr_cnn, momentum=cfg.momentum)
        raise ValueError(f"Unknown optimizer {cfg.optimizer!r}")

    if cfg.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
        )
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
        )
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
            momentum=cfg.momentum,
        )
    raise ValueError(f"Unknown optimizer {cfg.optimizer!r}")


def make_scheduler(optimizer, cfg: SchedulerConfig):
    """Create the requested LR scheduler."""
    if cfg.scheduler == "cosine":
        cos_t_max = max(cfg.epochs - cfg.lr_warmup_epochs, 1)
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cos_t_max,
        )
        if cfg.lr_warmup_epochs > 0:
            warm = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1e-2,
                end_factor=1.0,
                total_iters=cfg.lr_warmup_epochs,
            )
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warm, cos],
                milestones=[cfg.lr_warmup_epochs],
            )
        return cos
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=10,
        )
    return None


def load_p0_profilers() -> dict[str, Callable]:
    """Import profiling helpers from the sibling P0 project."""
    p0 = pathlib.Path(__file__).resolve().parents[2] / "P0"
    if str(p0) not in sys.path:
        sys.path.insert(0, str(p0))
    from training_utils import (  # noqa: WPS433
        compute_model_macs,
        measure_inference_latency,
        measure_model_size,
        measure_peak_ram,
    )

    return {
        "compute_model_macs": compute_model_macs,
        "measure_inference_latency": measure_inference_latency,
        "measure_model_size": measure_model_size,
        "measure_peak_ram": measure_peak_ram,
    }


class NullRun:
    """Minimal stub mimicking the subset of wandb.Run used by trainers."""

    def __init__(self):
        self.summary = {}

    def define_metric(self, *args, **kwargs):
        pass

    def log(self, *args, **kwargs):
        pass

    def finish(self):
        pass
