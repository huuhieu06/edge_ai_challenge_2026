"""Vẽ hình minh hoạ: ảnh kèm box ground-truth và đường cong huấn luyện intent."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # chạy được trên server không có màn hình
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from edge_ai.data.detection_data import list_images, read_classes
from edge_ai.utils import get_logger, load_json

log = get_logger()


def _draw(ax, img_path: Path, label_dir: Path, classes: list[str], colors) -> None:
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(img_path.stem)
    lbl = label_dir / f"{img_path.stem}.txt"
    if not lbl.exists():
        return
    for line in lbl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        c, x, y, w, h = int(float(c)), *map(float, (x, y, w, h))
        x1, y1 = (x - w / 2) * W, (y - h / 2) * H
        ax.add_patch(patches.Rectangle((x1, y1), w * W, h * H, fill=False, edgecolor=colors[c], lw=2))
        ax.text(x1, y1, classes[c], color="white", fontsize=8,
                bbox=dict(facecolor=colors[c], alpha=0.7, pad=1))


def plot_samples(cfg, n: int = 6, out: Path | None = None) -> Path:
    classes = read_classes(cfg.data_root)
    imgs = list_images(cfg.data_root / "train" / "images")
    cmap = plt.get_cmap("tab10")
    colors = {i: cmap(i % 10) for i in range(len(classes))}
    rng = np.random.default_rng(cfg.seed)
    picks = rng.choice(len(imgs), size=min(n, len(imgs)), replace=False)

    cols = 3
    rows = -(-len(picks) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, picks):
        _draw(ax, imgs[i], cfg.data_root / "train" / "labels", classes, colors)
    plt.tight_layout()
    out = out or cfg.out / "figures" / "train_samples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("Đã lưu %s", out)
    return out


def plot_intent_history(cfg, out: Path | None = None) -> Path:
    metrics = load_json(cfg.metrics_dir / "intent.json")
    h = metrics["history"]
    ep = [r["epoch"] for r in h]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ep, [r["train_loss"] for r in h], label="train_loss")
    ax[0].plot(ep, [r["val_loss"] for r in h], label="val_loss")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [r["val_acc"] for r in h], label="val_acc")
    ax[1].set_title("Val accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout()
    out = out or cfg.out / "figures" / "intent_history.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info("Đã lưu %s", out)
    return out
