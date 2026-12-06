import json

import pandas as pd
from PIL import Image

from edge_ai.submission.build import build_submission, detection_to_json
from edge_ai.submission.validate import validate_submission


def _fixture(tmp_path, n_boxes=3):
    img_dir = tmp_path / "test" / "images"
    img_dir.mkdir(parents=True)
    for i in (1, 2):
        Image.new("RGB", (320, 240)).save(img_dir / f"img_{i:04d}.png")
    sample = pd.DataFrame({
        "task_type": ["DETECTION", "DETECTION", "INTENT", "INTENT"],
        "sample_id": ["img_0001", "img_0002", "q_0001", "q_0002"],
        "prediction": ["[]", "[]", "COUNT", "COUNT"],
    })
    sample.to_csv(tmp_path / "sample_submission.csv", index=False)
    det = pd.DataFrame({
        "id": ["img_0001"] * n_boxes + ["img_0002"],
        "cls": [0] * n_boxes + [1],
        "conf": [0.9 - 0.01 * i for i in range(n_boxes)] + [0.5],
        "x1": [10.0] * (n_boxes + 1), "y1": [10.0] * (n_boxes + 1),
        "x2": [50.0] * (n_boxes + 1), "y2": [60.0] * (n_boxes + 1),
    })
    intent = pd.DataFrame({"question_id": ["q_0001", "q_0002"], "intent": ["LIST", "EXIST"]})
    return sample, det, intent


def test_detection_to_json_caps_and_sorts(tmp_path):
    _, det, _ = _fixture(tmp_path, n_boxes=5)
    m = detection_to_json(det, max_det=2)
    items = json.loads(m["img_0001"])
    assert len(items) == 2 and items[0]["score"] >= items[1]["score"]
    assert set(items[0]) == {"class_id", "score", "bbox"}


def test_build_then_validate_ok(tmp_path):
    _, det, intent = _fixture(tmp_path)
    out = tmp_path / "submission.csv"
    build_submission(tmp_path / "sample_submission.csv", det, intent, out)
    problems = validate_submission(out, tmp_path / "sample_submission.csv", tmp_path / "test" / "images",
                                   {"q_0001", "q_0002"}, num_classes=7)
    assert problems == []
    sub = pd.read_csv(out)
    assert sub.loc[sub.sample_id == "q_0001", "prediction"].item() == "LIST"


def test_validate_catches_bad_box_and_intent(tmp_path):
    _, det, intent = _fixture(tmp_path)
    out = tmp_path / "submission.csv"
    build_submission(tmp_path / "sample_submission.csv", det, intent, out)
    sub = pd.read_csv(out, keep_default_na=False)
    sub.loc[0, "prediction"] = json.dumps([{"class_id": 0, "score": 0.5, "bbox": [0, 0, 999, 10]}])
    sub.loc[2, "prediction"] = "WHATEVER"
    sub.to_csv(out, index=False)
    problems = validate_submission(out, tmp_path / "sample_submission.csv", tmp_path / "test" / "images",
                                   {"q_0001", "q_0002"}, num_classes=7)
    assert any("intent lạ" in p for p in problems) and any("box sai" in p for p in problems)
