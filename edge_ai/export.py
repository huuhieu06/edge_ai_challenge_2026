"""(Tuỳ chọn) Xuất detector sang TFLite INT8 và kiểm tra giới hạn dung lượng."""
from __future__ import annotations

import shutil
from pathlib import Path

from edge_ai.utils import get_logger

log = get_logger()


def export_tflite(cfg, weights: Path | None = None) -> Path:
    """Cần cài thêm tensorflow. Export lượng tử hoá INT8 dùng tập val làm dữ liệu hiệu chỉnh."""
    from ultralytics import YOLO

    weights = weights or cfg.models_dir / "detector_best.pt"
    model = YOLO(str(weights))
    exported = Path(str(model.export(format="tflite", int8=True, imgsz=cfg.detection.imgsz,
                                     data=str(cfg.data_yaml))))
    search_dir = exported if exported.is_dir() else exported.parent
    cands = sorted(search_dir.rglob("*int8*.tflite")) or sorted(search_dir.rglob("*.tflite"))
    if not cands:
        raise FileNotFoundError(f"Không thấy file .tflite trong {search_dir}")

    dest = cfg.models_dir / "detect_int8.tflite"
    shutil.copy(cands[0], dest)
    size = dest.stat().st_size
    ok = size <= cfg.detection.max_model_bytes
    log.info("TFLite: %s | %.1f KB | %s", dest.name, size / 1024,
             "OK (<= 1.5MB)" if ok else "VƯỢT 1.5MB -> cần thu nhỏ mô hình")
    return dest
