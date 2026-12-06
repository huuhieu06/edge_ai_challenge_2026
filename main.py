from __future__ import annotations
import argparse
import sys

from edge_ai.config import load_config
from edge_ai.utils import get_logger, save_json, set_seed

log = get_logger()

def cmd_extract(cfg, args) -> None:
    from edge_ai.data.extract import extract_dataset
    zip_path = args.zip or cfg.paths.zip_path
    if not zip_path:
        sys.exit("Cần --zip hoặc paths.zip_path trong config.")
    extract_dataset(zip_path, cfg.data_root)

def cmd_prepare(cfg, args) -> None:
    from edge_ai.data.detection_data import prepare_detection_data
    stats = prepare_detection_data(cfg)
    save_json(stats, cfg.metrics_dir / "dataset.json")

def cmd_train_det(cfg, args) -> None:
    from edge_ai.training.detector import train_detector
    train_detector(cfg)

def cmd_train_intent(cfg, args) -> None:
    from edge_ai.training.intent import train_intent
    train_intent(cfg)

def cmd_predict(cfg, args) -> None:
    if args.task in ("all", "det"):
        from edge_ai.inference.detector import predict_detection
        predict_detection(cfg)
    if args.task in ("all", "intent"):
        from edge_ai.inference.intent import predict_intent
        predict_intent(cfg)

def cmd_submit(cfg, args) -> None:
    import pandas as pd
    from edge_ai.submission.build import build_submission
    det_path = cfg.predictions_dir / "detection_predictions.csv"
    int_path = cfg.predictions_dir / "intent_predictions.csv"
    for p in (det_path, int_path):
        if not p.exists():
            sys.exit(f"Thiếu {p}. Hãy chạy `python main.py predict` trước.")
    build_submission(cfg.data_root / "sample_submission.csv",
                     pd.read_csv(det_path), pd.read_csv(int_path), cfg.submission_path,
                     max_det=cfg.detection.max_det, conf_thres=cfg.detection.conf_thres)

def cmd_validate(cfg, args) -> None:
    import pandas as pd
    from edge_ai.data.detection_data import read_classes
    from edge_ai.submission.validate import validate_submission

    test = pd.read_csv(cfg.data_root / "intent_test.csv")
    problems = validate_submission(
        cfg.submission_path, cfg.data_root / "sample_submission.csv",
        cfg.data_root / "test" / "images", set(test["question_id"].astype(str)),
        num_classes=len(read_classes(cfg.data_root)), max_det=cfg.detection.max_det)
    if problems:
        log.error("CHƯA ĐẠT: %s", "; ".join(problems))
        sys.exit(1)
    log.info("SẴN SÀNG NỘP: %s", cfg.submission_path)

def cmd_export(cfg, args) -> None:
    from edge_ai.export import export_tflite
    export_tflite(cfg)

def cmd_visualize(cfg, args) -> None:
    from edge_ai import visualization as viz
    viz.plot_samples(cfg)
    if (cfg.metrics_dir / "intent.json").exists():
        viz.plot_intent_history(cfg)

def cmd_all(cfg, args) -> None:
    args.task = "all"
    for fn in (cmd_prepare, cmd_train_det, cmd_train_intent, cmd_predict, cmd_submit, cmd_validate):
        fn(cfg, args)

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Edge AI Qualifier - detection + intent pipeline")
    p.add_argument("--config", default="configs/default.yaml", help="đường dẫn file YAML cấu hình")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("extract", help="giải nén file zip dữ liệu")
    s.add_argument("--zip", help="đường dẫn file zip")
    s.set_defaults(func=cmd_extract)
    sub.add_parser("prepare", help="kiểm tra nhãn, chia train/val, dựng dataset YOLO").set_defaults(func=cmd_prepare)
    sub.add_parser("train-det", help="huấn luyện tiny YOLOv8").set_defaults(func=cmd_train_det)
    sub.add_parser("train-intent", help="huấn luyện TextCNN").set_defaults(func=cmd_train_intent)
    s = sub.add_parser("predict", help="suy luận trên tập test")
    s.add_argument("--task", choices=["all", "det", "intent"], default="all")
    s.set_defaults(func=cmd_predict)
    sub.add_parser("submit", help="ghép submission.csv").set_defaults(func=cmd_submit)
    sub.add_parser("validate", help="kiểm tra submission.csv").set_defaults(func=cmd_validate)
    sub.add_parser("export-tflite", help="(tuỳ chọn) xuất TFLite INT8").set_defaults(func=cmd_export)
    sub.add_parser("visualize", help="vẽ ảnh mẫu và đường cong huấn luyện").set_defaults(func=cmd_visualize)
    sub.add_parser("all", help="chạy toàn bộ pipeline").set_defaults(func=cmd_all)
    return p

def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    args.func(cfg, args)

if __name__ == "__main__":
    main()
