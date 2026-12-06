"""Tiny YOLOv8 tự thiết kế, thu nhỏ để thoả ngân sách <= 200k tham số."""
from __future__ import annotations

from pathlib import Path

import yaml

from edge_ai.utils import get_logger

log = get_logger()


def build_cfg(num_classes: int, c1: int = 16, c2: int = 32, c3: int = 48, c4: int = 56,
              h8: int = 48, h4: int = 32) -> dict:
    """Kiến trúc YOLOv8 rút gọn với head ở stride 4 (P2) để bắt vật nhỏ.

    Backbone: Conv/C2f xuống P4/16. Head: upsample -> nối P3 (stride 8) -> upsample
    -> nối P2 (stride 4) -> Detect chỉ trên stride 4.
    """
    return {
        "nc": num_classes, "depth_multiple": 1.0, "width_multiple": 1.0,
        "backbone": [
            [-1, 1, "Conv", [c1, 3, 2]],     # 0  P1/2
            [-1, 1, "Conv", [c2, 3, 2]],     # 1  P2/4
            [-1, 1, "C2f", [c2, True]],      # 2  (nối vào head stride 4)
            [-1, 1, "Conv", [c3, 3, 2]],     # 3  P3/8
            [-1, 1, "C2f", [c3, True]],      # 4  (nối vào head stride 8)
            [-1, 1, "Conv", [c4, 3, 2]],     # 5  P4/16
            [-1, 1, "C2f", [c4, True]],      # 6
        ],
        "head": [
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],   # 7   -> stride 8
            [[-1, 4], 1, "Concat", [1]],                     # 8
            [-1, 1, "C2f", [h8]],                            # 9
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],   # 10  -> stride 4
            [[-1, 2], 1, "Concat", [1]],                     # 11
            [-1, 1, "C2f", [h4]],                            # 12
            [[12], 1, "Detect", [num_classes]],              # 13  stride 4
        ],
    }


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def select_model(num_classes: int, candidates: list[dict], max_params: int, yaml_path: Path):
    """Thử lần lượt các cấu hình (lớn -> nhỏ), chọn cái đầu tiên thoả ngân sách tham số.

    Model khởi tạo từ YAML nên KHÔNG nạp trọng số pretrained.
    Trả về (YOLO model, cấu hình đã chọn, số tham số).
    """
    from ultralytics import YOLO

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    for cand in candidates:
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(build_cfg(num_classes, **cand), f, sort_keys=False)
        model = YOLO(str(yaml_path))
        n = count_params(model.model)
        log.info("Thử %s -> %s tham số", cand, f"{n:,}")
        if n <= max_params:
            log.info("Chọn cấu hình: %s | %s / %s tham số", cand, f"{n:,}", f"{max_params:,}")
            return model, cand, n
    raise ValueError(f"Tất cả cấu hình đều vượt {max_params:,} tham số, cần thu nhỏ thêm.")
