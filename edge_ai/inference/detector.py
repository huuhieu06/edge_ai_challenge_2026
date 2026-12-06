from __future__ import annotations

from pathlib import Path

import pandas as pd

from edge_ai.data.detection_data import list_images, read_classes
from edge_ai.utils import get_logger, yolo_device

log = get_logger()

COLUMNS = ["id", "cls", "name", "conf", "x", "y", "w", "h", "x1", "y1", "x2", "y2"]


def predict_detection(cfg, weights: Path | None = None) -> pd.DataFrame:
    """1 model, 1 lần suy luận, không TTA/ensemble."""
    from ultralytics import YOLO

    weights = weights or cfg.models_dir / "detector_best.pt"
    if not Path(weights).exists():
        raise FileNotFoundError(f"Không thấy checkpoint: {weights}. Hãy chạy `train-det` trước.")

    det = cfg.detection
    classes = read_classes(cfg.data_root)
    test_dir = cfg.data_root / "test" / "images"
    model = YOLO(str(weights))
    results = model.predict(source=str(test_dir), imgsz=det.imgsz, conf=det.conf_thres,
                            iou=det.iou_thres, max_det=det.max_det, device=yolo_device(),
                            stream=True, verbose=False)

    rows = []
    for r in results:
        img_id = Path(r.path).stem
        orig_h, orig_w = r.orig_shape
        for b in r.boxes:
            cls_id = int(b.cls.item())
            x1, y1, x2, y2 = map(float, b.xyxy[0].cpu().tolist())
            x1, x2 = max(0.0, min(x1, float(orig_w))), max(0.0, min(x2, float(orig_w)))
            y1, y2 = max(0.0, min(y1, float(orig_h))), max(0.0, min(y2, float(orig_h)))
            if x2 <= x1 or y2 <= y1:
                continue
            x, y, w, h = map(float, b.xywhn[0].cpu().tolist())
            rows.append([img_id, cls_id, classes[cls_id], float(b.conf.item()), x, y, w, h, x1, y1, x2, y2])

    df = pd.DataFrame(rows, columns=COLUMNS)
    n_imgs = len(list_images(test_dir))
    log.info("Detection: %d box | %d/%d ảnh có box", len(df), df["id"].nunique() if len(df) else 0, n_imgs)

    out = cfg.predictions_dir / "detection_predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df
