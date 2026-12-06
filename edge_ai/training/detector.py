"""Huấn luyện và đánh giá detector tiny YOLOv8."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from edge_ai.data.detection_data import read_classes
from edge_ai.models.tiny_yolo import count_params, select_model
from edge_ai.utils import get_logger, save_json, yolo_device

log = get_logger()


def _find_checkpoint(run_dir: Path) -> Path:
    for name in ("best.pt", "last.pt"):
        p = run_dir / "weights" / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Không tìm thấy best.pt hoặc last.pt trong {run_dir}")


def evaluate_detector(cfg, weights: Path, classes: list[str]) -> dict:
    """Đánh giá trên tập val với conf thấp và max_det theo luật cuộc thi."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    m = model.val(data=str(cfg.data_yaml), imgsz=cfg.detection.imgsz,
                  conf=cfg.detection.conf_thres, iou=cfg.detection.iou_thres,
                  max_det=cfg.detection.max_det, device=yolo_device())
    per_class = pd.DataFrame({
        "class": [classes[int(i)] for i in m.box.ap_class_index],
        "AP50": m.box.ap50, "AP50-95": m.box.ap,
    }).sort_values("AP50-95")
    metrics = {
        "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "per_class": per_class.round(4).to_dict("records"),
    }
    log.info("mAP50=%.3f | mAP50-95=%.3f | P=%.3f | R=%.3f",
             metrics["mAP50"], metrics["mAP50-95"], metrics["precision"], metrics["recall"])
    log.info("AP theo lớp:\n%s", per_class.round(3).to_string(index=False))
    return metrics


def train_detector(cfg) -> Path:
    if not cfg.data_yaml.exists():
        raise FileNotFoundError(f"Chưa có {cfg.data_yaml}. Hãy chạy `python main.py prepare` trước.")

    det = cfg.detection
    classes = read_classes(cfg.data_root)
    model, chosen, num_params = select_model(
        len(classes), det.candidates, det.max_params, cfg.out / "tiny_yolov8_edge.yaml")

    log.info("Bắt đầu huấn luyện từ đầu (pretrained=False)")
    model.train(
        data=str(cfg.data_yaml.resolve()),
        imgsz=det.imgsz,
        seed=cfg.seed,
        pretrained=False,
        max_det=det.max_det,
        device=yolo_device(),
        project=str(cfg.runs_dir.resolve()),
        name=det.run_name,
        exist_ok=True,
        plots=True,
        **det.train_args,
    )

    run_dir = Path(model.trainer.save_dir)
    best = _find_checkpoint(run_dir)
    final = cfg.models_dir / "detector_best.pt"
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, final)

    from ultralytics import YOLO
    n_final = count_params(YOLO(str(final)).model)
    log.info("Checkpoint: %s | %s tham số", final, f"{n_final:,}")
    if n_final > det.max_params:
        raise ValueError(f"Model vượt ngân sách tham số: {n_final:,} > {det.max_params:,}")

    metrics = evaluate_detector(cfg, final, classes)
    metrics.update({"params": n_final, "param_budget": det.max_params, "architecture": chosen})
    save_json(metrics, cfg.metrics_dir / "detector.json")
    return final
