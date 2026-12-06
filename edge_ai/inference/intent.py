"""Suy luận intent bằng TextCNN đã huấn luyện."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from edge_ai.data.intent_data import Vocab, load_intent_csvs
from edge_ai.models.textcnn import TextCNN
from edge_ai.utils import get_device, get_logger

log = get_logger()


def load_textcnn(cfg, models_dir: Path | None = None) -> tuple[TextCNN, Vocab]:
    models_dir = models_dir or cfg.models_dir
    meta, weights = models_dir / "textcnn_meta.json", models_dir / "textcnn.pt"
    if not (meta.exists() and weights.exists()):
        raise FileNotFoundError(f"Thiếu {weights} hoặc {meta}. Hãy chạy `train-intent` trước.")
    vocab = Vocab.load(meta)
    ic = cfg.intent
    model = TextCNN(len(vocab.itos), len(vocab.lab2id), vocab.pad_idx,
                    ic.emb_dim, ic.num_filters, tuple(ic.kernel_sizes), ic.dropout)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(get_device()).eval(), vocab


def predict_texts(model: TextCNN, vocab: Vocab, texts) -> tuple[list[str], list[float]]:
    device = next(model.parameters()).device
    x = torch.tensor(vocab.encode_batch(list(texts))).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1).cpu().numpy()
    id2lab = vocab.id2lab
    return [id2lab[i] for i in prob.argmax(1)], [round(float(p), 4) for p in prob.max(1)]


def predict_intent(cfg) -> pd.DataFrame:
    _, test = load_intent_csvs(cfg.data_root)
    model, vocab = load_textcnn(cfg)
    labels, conf = predict_texts(model, vocab, test["question"])
    out = test[["question_id", "question"]].copy()
    out["intent"], out["conf"] = labels, conf
    log.info("Intent: %d câu | phân bố %s", len(out), out["intent"].value_counts().to_dict())

    path = cfg.predictions_dir / "intent_predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out
