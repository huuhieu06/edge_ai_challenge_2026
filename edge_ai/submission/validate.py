"""Kiểm tra submission trước khi nộp: cấu trúc, nhãn intent, JSON và hộp detection."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image

from edge_ai.utils import get_logger

log = get_logger()

VALID_INTENTS = {"COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"}


def validate_submission(sub_path: Path, sample_path: Path, test_img_dir: Path,
                        test_question_ids: set[str], num_classes: int, max_det: int = 100) -> list[str]:
    """Trả về danh sách vấn đề; rỗng nghĩa là sẵn sàng nộp."""
    chk = pd.read_csv(sub_path, keep_default_na=False)
    ref = pd.read_csv(sample_path, keep_default_na=False)
    problems: list[str] = []

    # 1) Cấu trúc
    if chk.columns.tolist() != ref.columns.tolist():
        problems.append("cột khác mẫu")
    if chk["sample_id"].tolist() != ref["sample_id"].tolist():
        problems.append("sample_id không khớp/đúng thứ tự")
    if chk["task_type"].tolist() != ref["task_type"].tolist():
        problems.append("task_type không khớp")
    if chk["sample_id"].duplicated().any():
        problems.append("trùng sample_id")
    if (chk["prediction"].astype(str).str.strip() == "").any():
        problems.append("prediction trống")

    # 2) INTENT
    it = chk[chk["task_type"] == "INTENT"]
    bad = sorted(set(it["prediction"]) - VALID_INTENTS)
    if bad:
        problems.append(f"nhãn intent lạ: {bad}")
    if set(it["sample_id"]) != set(test_question_ids):
        problems.append("ID INTENT không khớp intent_test.csv")

    # 3) DETECTION
    img_size = {p.stem: Image.open(p).size for p in sorted(test_img_dir.glob("*.png"))}
    det = chk[chk["task_type"] == "DETECTION"]
    if set(det["sample_id"]) != set(img_size):
        problems.append("ID DETECTION không khớp ảnh test")

    n_box = bad_json = max_boxes = 0
    box_errors: list[tuple] = []
    for sid, pred in zip(det["sample_id"], det["prediction"]):
        try:
            items = json.loads(pred)
        except json.JSONDecodeError:
            bad_json += 1
            continue
        max_boxes = max(max_boxes, len(items))
        W, H = img_size.get(str(sid), (None, None))
        for b in items:
            n_box += 1
            if set(b) != {"class_id", "score", "bbox"}:
                box_errors.append((sid, "sai khoá", list(b)))
                continue
            if not 0 <= b["class_id"] < num_classes:
                box_errors.append((sid, "class_id ngoài khoảng", b["class_id"]))
            if not 0 <= b["score"] <= 1:
                box_errors.append((sid, "score ngoài [0,1]", b["score"]))
            if len(b["bbox"]) != 4:
                box_errors.append((sid, "bbox không đủ 4 số", b["bbox"]))
                continue
            x1, y1, x2, y2 = b["bbox"]
            if x2 <= x1 or y2 <= y1:
                box_errors.append((sid, "bbox sai (x2<=x1 hoặc y2<=y1)", b["bbox"]))
            if W and (x1 < 0 or y1 < 0 or x2 > W or y2 > H):
                box_errors.append((sid, f"bbox vượt ảnh {W}x{H}", b["bbox"]))

    log.info("INTENT: %d dòng | DETECTION: %d dòng, %d box, tối đa %d box/ảnh",
             len(it), len(det), n_box, max_boxes)
    if bad_json:
        problems.append(f"{bad_json} prediction DETECTION không phải JSON")
    if box_errors:
        for e in box_errors[:10]:
            log.warning("  %s", e)
        problems.append(f"{len(box_errors)} box sai định dạng")
    if max_boxes > max_det:
        problems.append(f"có ảnh > {max_det} bbox (sẽ bị từ chối chấm)")
    return problems
