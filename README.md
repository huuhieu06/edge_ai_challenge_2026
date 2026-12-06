# Edge AI Challenge 2026 – Qualifier

Giải pháp cho vòng loại **Edge AI Challenge 2026**, gồm hai nhiệm vụ chạy trên thiết bị biên với ngân sách mô hình rất nhỏ:

| Nhiệm vụ | Mô hình | Ràng buộc | Kết quả (tập val) |
|---|---|---|---|
| **Detection** – 7 loại đồ vật (bottle, cup, phone, book, mouse, box, toy_car) | Tiny YOLOv8 tự thiết kế, train từ đầu, head stride 4 | ≤ 200k tham số, ≤ 100 box/ảnh | **195,943 tham số**, AP50 ≈ 0.89 / AP50-95 ≈ 0.64 (trung bình 7 lớp) |
| **Intent** – 5 loại ý định câu hỏi tiếng Việt không dấu (COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE) | TextCNN (kernel 2/3/4) | Bắt buộc dùng TextCNN | **35,845 tham số**, accuracy 100% (baseline TF-IDF + LR: 95.9%) |

AP theo lớp của detector (tập val 1,200 ảnh):

| Lớp | AP50 | AP50-95 |
|---|---|---|
| box | 0.970 | 0.752 |
| book | 0.927 | 0.734 |
| cup | 0.927 | 0.663 |
| phone | 0.885 | 0.620 |
| bottle | 0.913 | 0.592 |
| mouse | 0.805 | 0.547 |
| toy_car | 0.809 | 0.539 |

## Điểm nhấn kỹ thuật

- **Detector siêu nhỏ có kiểm soát ngân sách**: `select_model` thử các cấu hình từ lớn đến nhỏ và chọn cấu hình đầu tiên ≤ 200k tham số; sau khi train còn kiểm tra lại checkpoint.
- **Head ở stride 4 (P2)** nối với đường P3 để bắt vật nhỏ ở ảnh 320×240, thay vì head đa tỉ lệ nặng.
- **Chia train/val phân tầng** theo lớp hiếm nhất của từng ảnh (ảnh nhiều lớp), kết quả val chiếm 19.6–20.4% box ở mọi lớp.
- **Kiểm tra dữ liệu tự động**: phát hiện sai số cột, class_id ngoài khoảng, box tràn ảnh, nhãn rỗng, thiếu ảnh/nhãn.
- **Suy luận đúng luật cuộc thi**: 1 model, 1 lần suy luận, không TTA/ensemble, `conf=0.001`, tối đa 100 box/ảnh.
- **Bộ kiểm tra submission** (`validate`): cấu trúc file, nhãn intent hợp lệ, JSON, class_id/score/bbox, bbox nằm trong kích thước thật của từng ảnh.
- Cấu hình qua YAML, CLI một điểm vào, có unit test, tách rõ từng bước nên chạy lại độc lập được.

## Cấu trúc thư mục

```
edge-ai-qualifier/
├── main.py                     # CLI: extract / prepare / train-det / train-intent / predict / submit / validate ...
├── configs/default.yaml        # toàn bộ siêu tham số
├── requirements.txt
├── edge_ai/
│   ├── config.py               # dataclass + nạp YAML
│   ├── utils.py                # seed, logging, JSON, device
│   ├── data/
│   │   ├── extract.py          # giải nén zip
│   │   ├── detection_data.py   # đọc/kiểm tra nhãn, chia tập, dựng dataset YOLO
│   │   └── intent_data.py      # tokenizer, từ điển, mã hoá, chia tập
│   ├── models/
│   │   ├── tiny_yolo.py        # sinh YAML kiến trúc + chọn theo ngân sách tham số
│   │   └── textcnn.py
│   ├── training/
│   │   ├── detector.py         # train + đánh giá YOLO
│   │   └── intent.py           # train + đánh giá TextCNN + baseline
│   ├── inference/
│   │   ├── detector.py
│   │   └── intent.py
│   ├── submission/
│   │   ├── build.py            # ghép submission.csv
│   │   └── validate.py         # kiểm tra trước khi nộp
│   ├── export.py               # (tuỳ chọn) TFLite INT8
│   └── visualization.py
└── tests/
```

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cách chạy

Mặc định, project đọc dữ liệu từ `data/` (có thể đổi bằng `paths.data_root` trong `configs/default.yaml`). Cấu trúc cần có:

```
data/
├── classes.txt
├── intent_train.csv
├── intent_test.csv
├── sample_submission.csv
├── train/
│   ├── images/
│   └── labels/
└── test/
    └── images/
```

Nếu dữ liệu nằm trong file zip, giải nén thẳng vào thư mục được cấu hình làm `data_root`:

```bash
python main.py extract --zip path/to/edge-ai-challenge-qualifiers.zip
```

Chạy từng bước:

```bash
python main.py prepare        # kiểm tra nhãn, chia train/val, dựng dataset YOLO
python main.py train-det      # train tiny YOLOv8 (cần GPU để nhanh)
python main.py train-intent   # train TextCNN (chạy được trên CPU)
python main.py predict        # suy luận trên tập test
python main.py submit         # ghép outputs/submission.csv
python main.py validate       # kiểm tra định dạng trước khi nộp
```

Hoặc chạy toàn bộ: `python main.py all`.

Các lệnh phụ: `visualize` (vẽ ảnh mẫu + đường cong train), `export-tflite` (cần `pip install tensorflow`), `predict --task det|intent`.

Dùng cấu hình riêng: `python main.py --config configs/my.yaml train-det` 

## Kết quả đầu ra (`outputs/`)

```
dataset/        dataset YOLO (images/labels × train/val + data.yaml)
models/         detector_best.pt, textcnn.pt, textcnn_meta.json
                detect_int8.tflite (tuỳ chọn, tạo bằng export-tflite)
runs/            kết quả huấn luyện YOLO
metrics/        dataset.json, detector.json, intent.json (kèm lịch sử train)
predictions/    detection_predictions.csv, intent_predictions.csv
figures/        ảnh minh hoạ
submission.csv  file nộp bài
```

## Kiểm thử

```bash
pytest -q
```

## Ghi chú

- Detector khởi tạo từ YAML, **không** dùng trọng số pretrained (`pretrained=False`).
- Bản gốc (notebook) chạy trên Kaggle/Colab; project này bỏ phụ thuộc `google.colab`, `/kaggle/working`, `!pip` và dùng đường dẫn cấu hình được. Ảnh được symlink (tự chuyển sang copy nếu hệ điều hành không cho symlink).
- Bước export TFLite INT8 trong notebook gốc đang bị comment; ở đây được tách thành lệnh tuỳ chọn.
