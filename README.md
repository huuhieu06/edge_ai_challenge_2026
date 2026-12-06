# Edge AI Challenge 2026

| Thành phần | Mô hình | Ràng buộc | Kết quả |
|:---:|:---:|:---:|:---:|
| **Detection mAP50**<br><small><em>7 loại đồ vật</em></small> | Tiny YOLOv8 | ≤ 200K parameters | **195,943 parameters**<br>AP50 ≈ 0.89<br>AP50-95 ≈ 0.64 |
| **Intent TextCNN**<br><small><em>5 loại ý định câu hỏi tiếng Việt</em></small> | TextCNN<br><small><em>(Kernel 2/3/4)</em></small> | TextCNN lượng tử hóa INT8| **35,845 parameters**<br>Accuracy: 100% |

**mAP50**, **mAP50-95** theo lớp của detector:

| Lớp | AP50 | AP50-95 |
|---|---|---|
| box | 0.970 | 0.752 |
| book | 0.927 | 0.734 |
| cup | 0.927 | 0.663 |
| phone | 0.885 | 0.620 |
| bottle | 0.913 | 0.592 |
| mouse | 0.805 | 0.547 |
| toy_car | 0.809 | 0.539 |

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

Project đọc dữ liệu từ `data/` (có thể đổi bằng `paths.data_root` trong `configs/default.yaml`). Cấu trúc data cần có:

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
