"""TextCNN nhẹ (~36k tham số) cho phân loại intent."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, pad_idx: int,
                 emb_dim: int = 64, num_filters: int = 32,
                 kernel_sizes: tuple[int, ...] = (2, 3, 4), dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # x: (B, L)
        e = self.embedding(x).transpose(1, 2)                   # (B, emb_dim, L)
        feats = [F.relu(conv(e)).max(dim=2).values for conv in self.convs]
        return self.fc(self.dropout(torch.cat(feats, dim=1)))   # (B, num_classes) logits


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
