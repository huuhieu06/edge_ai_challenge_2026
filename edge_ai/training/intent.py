"""Huấn luyện và đánh giá TextCNN cho bài toán intent."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from edge_ai.data.intent_data import Vocab, load_intent_csvs, split_intent
from edge_ai.models.textcnn import TextCNN, count_params
from edge_ai.utils import get_device, get_logger, save_json, set_seed

log = get_logger()


def build_model(cfg, vocab: Vocab) -> TextCNN:
    ic = cfg.intent
    if vocab.max_len < max(ic.kernel_sizes):
        raise ValueError(f"max_len={vocab.max_len} phải >= kernel lớn nhất {max(ic.kernel_sizes)}")
    return TextCNN(len(vocab.itos), len(vocab.lab2id), vocab.pad_idx,
                   ic.emb_dim, ic.num_filters, tuple(ic.kernel_sizes), ic.dropout)


def _evaluate(model, dl, criterion, device) -> tuple[float, float]:
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss_sum += criterion(out, yb).item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
    return loss_sum / total, correct / total


def train_intent(cfg) -> Path:
    ic = cfg.intent
    set_seed(cfg.seed)
    device = get_device()

    train_df, _ = load_intent_csvs(cfg.data_root)
    tr_df, va_df = split_intent(train_df, ic.val_size, cfg.seed)
    log.info("Intent: train=%d | val=%d | nhãn=%s", len(tr_df), len(va_df), sorted(train_df["intent"].unique()))

    vocab = Vocab.build(tr_df["question"], train_df["intent"])
    log.info("Từ điển=%d | max_len=%d", len(vocab.itos), vocab.max_len)

    X_tr, X_va = vocab.encode_batch(tr_df["question"]), vocab.encode_batch(va_df["question"])
    y_tr = tr_df["intent"].map(vocab.lab2id).to_numpy()
    y_va = va_df["intent"].map(vocab.lab2id).to_numpy()

    train_dl = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                          batch_size=ic.batch_size, shuffle=True)
    val_dl = DataLoader(TensorDataset(torch.tensor(X_va), torch.tensor(y_va)), batch_size=32)

    counts = np.bincount(y_tr, minlength=len(vocab.lab2id))
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float, device=device))

    model = build_model(cfg, vocab).to(device)
    log.info("TextCNN: %s tham số", f"{count_params(model):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=ic.lr, weight_decay=ic.weight_decay)

    best_acc, best_loss, best_state, wait = 0.0, 1e9, None, 0
    history = []
    for ep in range(1, ic.epochs + 1):
        model.train()
        tr_loss, n = 0.0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(yb)
            n += len(yb)

        va_loss, va_acc = _evaluate(model, val_dl, criterion, device)
        history.append({"epoch": ep, "train_loss": tr_loss / n, "val_loss": va_loss, "val_acc": va_acc})
        if ep == 1 or ep % 10 == 0:
            log.info("ep %3d | train loss %.3f | val loss %.3f | val acc %.3f", ep, tr_loss / n, va_loss, va_acc)

        if va_acc > best_acc or (va_acc == best_acc and va_loss < best_loss):
            best_acc, best_loss, wait = va_acc, va_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= ic.patience:
                log.info("Dừng sớm ở epoch %d", ep)
                break

    model.load_state_dict(best_state)
    log.info("Tốt nhất: val acc %.3f | val loss %.4f", best_acc, best_loss)

    # ---- đánh giá chi tiết trên val ----
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X_va).to(device)).argmax(1).cpu().numpy()
    names = [k for k, _ in sorted(vocab.lab2id.items(), key=lambda kv: kv[1])]
    labels = list(range(len(names)))
    report = classification_report(y_va, pred, labels=labels, target_names=names,
                                   zero_division=0, output_dict=True)
    log.info("\n%s", classification_report(y_va, pred, labels=labels, target_names=names, zero_division=0))

    # Baseline TF-IDF + LogisticRegression, chỉ để so sánh (không dùng để nộp bài)
    baseline_acc = _tfidf_baseline(tr_df, va_df)
    log.info("Baseline TF-IDF + LR: acc=%.3f", baseline_acc)

    models_dir = cfg.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    weights_path = models_dir / "textcnn.pt"
    torch.save(best_state, weights_path)
    vocab.save(models_dir / "textcnn_meta.json")

    save_json({
        "accuracy": float(accuracy_score(y_va, pred)),
        "macro_f1": float(f1_score(y_va, pred, average="macro", zero_division=0)),
        "baseline_tfidf_lr_accuracy": baseline_acc,
        "params": count_params(model),
        "confusion_matrix": {"labels": names, "matrix": confusion_matrix(y_va, pred, labels=labels).tolist()},
        "report": report,
        "history": history,
    }, cfg.metrics_dir / "intent.json")
    return weights_path


def _tfidf_baseline(tr_df: pd.DataFrame, va_df: pd.DataFrame) -> float:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), analyzer="char_wb"),
                        LogisticRegression(max_iter=1000, class_weight="balanced"))
    clf.fit(tr_df["question"], tr_df["intent"])
    return float(accuracy_score(va_df["intent"], clf.predict(va_df["question"])))
