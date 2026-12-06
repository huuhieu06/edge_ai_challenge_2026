"""Cấu hình dạng dataclass, nạp từ YAML và gộp lên giá trị mặc định."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    zip_path: str | None = None
    data_root: str = "data/raw"
    output_dir: str = "outputs"


def _default_train_args() -> dict[str, Any]:
    return dict(
        epochs=200, batch=32, patience=60,
        optimizer="AdamW", lr0=0.002, lrf=0.01, weight_decay=0.0005,
        warmup_epochs=5, cos_lr=True,
        mosaic=1.0, close_mosaic=20, scale=0.4, translate=0.1, degrees=3.0,
        fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, mixup=0.0,
        workers=2,
    )


def _default_candidates() -> list[dict[str, int]]:
    return [
        dict(c1=16, c2=32, c3=48, c4=64, h8=48, h4=32),
        dict(c1=16, c2=32, c3=48, c4=56, h8=48, h4=32),
        dict(c1=16, c2=32, c3=40, c4=56, h8=40, h4=32),
        dict(c1=16, c2=32, c3=40, c4=48, h8=40, h4=32),
        dict(c1=16, c2=24, c3=40, c4=48, h8=32, h4=24),
    ]


@dataclass
class DetectionConfig:
    imgsz: int = 320
    max_det: int = 100
    max_params: int = 200_000
    max_model_bytes: int = int(1.5 * 1024 * 1024)
    val_size: float = 0.2
    conf_thres: float = 0.001
    iou_thres: float = 0.6
    run_name: str = "tiny_edgeai"
    candidates: list[dict[str, int]] = field(default_factory=_default_candidates)
    train_args: dict[str, Any] = field(default_factory=_default_train_args)


@dataclass
class IntentConfig:
    val_size: float = 0.2
    kernel_sizes: tuple[int, ...] = (2, 3, 4)
    emb_dim: int = 64
    num_filters: int = 32
    dropout: float = 0.5
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 100
    patience: int = 20


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    seed: int = 42
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    intent: IntentConfig = field(default_factory=IntentConfig)

    # ---- đường dẫn dẫn xuất -------------------------------------------------
    @property
    def data_root(self) -> Path:
        return Path(self.paths.data_root)

    @property
    def out(self) -> Path:
        return Path(self.paths.output_dir)

    @property
    def yolo_dataset_dir(self) -> Path:
        return self.out / "dataset"

    @property
    def data_yaml(self) -> Path:
        return self.yolo_dataset_dir / "data.yaml"

    @property
    def runs_dir(self) -> Path:
        return self.out / "runs"

    @property
    def models_dir(self) -> Path:
        return self.out / "models"

    @property
    def metrics_dir(self) -> Path:
        return self.out / "metrics"

    @property
    def predictions_dir(self) -> Path:
        return self.out / "predictions"

    @property
    def submission_path(self) -> Path:
        return self.out / "submission.csv"


def _build(cls, data: dict[str, Any] | None):
    """Dựng dataclass phẳng từ dict, bỏ qua khoá lạ, gộp dict lồng nhau."""
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Khoá không hợp lệ trong {cls.__name__}: {sorted(unknown)}")
    obj = cls()
    for key, value in data.items():
        current = getattr(obj, key)
        if isinstance(current, dict) and isinstance(value, dict):
            value = {**current, **value}          # gộp, không thay thế
        elif isinstance(current, tuple) and isinstance(value, list):
            value = tuple(value)
        setattr(obj, key, value)
    return obj


def load_config(path: str | Path | None = None) -> Config:
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    cfg = Config()
    cfg.paths = _build(PathsConfig, raw.get("paths"))
    cfg.detection = _build(DetectionConfig, raw.get("detection"))
    cfg.intent = _build(IntentConfig, raw.get("intent"))
    cfg.seed = int(raw.get("seed", cfg.seed))
    return cfg
