from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from edge_ai.utils import get_logger

log = get_logger()


def detection_to_json(det_df: pd.DataFrame, max_det: int) -> dict[str, str]:
    """image id -> chuỗi JSON [{class_id, score, bbox[x1,y1,x2,y2]}], tối đa max_det box."""
    det_map: dict[str, str] = {}
    if det_df.empty:
        return det_map
    top = (det_df.sort_values(["id", "conf"], ascending=[True, False])
                 .groupby("id", group_keys=False).head(max_det))
    for img_id, g in top.groupby("id"):
        items = [{
            "class_id": int(r.cls),
            "score": round(min(max(float(r.conf), 0.0), 1.0), 4),
            "bbox": [round(float(r.x1), 1), round(float(r.y1), 1),
                     round(float(r.x2), 1), round(float(r.y2), 1)],
        } for r in g.itertuples()]
        det_map[str(img_id)] = json.dumps(items, separators=(",", ":"))
    return det_map


def build_submission(sample_path: Path, det_df: pd.DataFrame, intent_df: pd.DataFrame,
                     out_path: Path, max_det: int = 100, conf_thres: float = 0.001) -> pd.DataFrame:
    sub = pd.read_csv(sample_path, keep_default_na=False)
    det_df = det_df[det_df["conf"] >= conf_thres]
    det_map = detection_to_json(det_df, max_det)
    intent_map = dict(zip(intent_df["question_id"].astype(str), intent_df["intent"]))

    def fill(row) -> str:
        sid = str(row["sample_id"])
        if row["task_type"] == "DETECTION":
            return det_map.get(sid, "[]")
        if row["task_type"] == "INTENT":
            return intent_map.get(sid, row["prediction"])
        return row["prediction"]

    sub["prediction"] = sub.apply(fill, axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    log.info("Đã ghi %s | %d dòng", out_path, len(sub))
    return sub
