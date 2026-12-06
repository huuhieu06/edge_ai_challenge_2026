import numpy as np
import pandas as pd

from edge_ai.config import load_config
from edge_ai.data.detection_data import load_annotations, split_ids
from edge_ai.data.intent_data import PAD, UNK, Vocab, split_intent, tokenize


def test_tokenize_keeps_vietnamese_accents():
    assert tokenize("  Có bao nhiêu CHAI? ") == ["có", "bao", "nhiêu", "chai"]


def test_vocab_encode_pad_unk_and_roundtrip(tmp_path):
    texts = ["co bao nhieu chai", "chai o dau"]
    v = Vocab.build(texts, ["COUNT", "LOCATION"])
    assert v.itos[:2] == [PAD, UNK] and v.max_len == 4
    ids = v.encode("chai la gi")
    assert len(ids) == 4 and ids[-1] == v.pad_idx and v.stoi[UNK] in ids
    v.save(tmp_path / "m.json")
    v2 = Vocab.load(tmp_path / "m.json")
    assert v2.itos == v.itos and v2.lab2id == v.lab2id and v2.encode("chai o dau") == v.encode("chai o dau")


def test_split_intent_is_stratified():
    df = pd.DataFrame({"question": [f"q{i}" for i in range(100)],
                       "intent": ["A", "B", "C", "D", "E"] * 20})
    tr, va = split_intent(df, 0.2, 42)
    assert len(tr) == 80 and len(va) == 20
    assert va["intent"].value_counts().nunique() == 1


def _make_det_root(root, n=40, classes=("a", "b", "c")):
    (root / "train" / "labels").mkdir(parents=True)
    (root / "train" / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        lines = [f"{rng.integers(len(classes))} 0.5 0.5 0.2 0.2" for _ in range(2)]
        (root / "train" / "labels" / f"img_{i:04d}.txt").write_text("\n".join(lines))
    (root / "train" / "labels" / "bad.txt").write_text("9 0.5 0.5 0.2 0.2\n1 0.5 0.5")
    return list(classes)


def test_load_annotations_reports_errors(tmp_path):
    classes = _make_det_root(tmp_path)
    df, errors, empty = load_annotations(tmp_path, classes)
    kinds = {e[2] for e in errors}
    assert "class_id ngoài khoảng" in kinds and "sai số cột" in kinds
    assert len(df) == 40 * 2 + 1 and empty == []


def test_split_ids_no_overlap_and_covers_all(tmp_path):
    classes = _make_det_root(tmp_path)
    df, _, _ = load_annotations(tmp_path, classes)
    df = df[df["id"] != "bad"]
    all_ids = set(df["id"]) | {"img_no_box"}
    tr, va = split_ids(df, all_ids, 0.2, 42)
    assert not set(tr) & set(va)
    assert set(tr) | set(va) == all_ids
    assert "img_no_box" in tr


def test_config_merges_train_args(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("seed: 7\ndetection:\n  train_args: {epochs: 3}\nintent:\n  kernel_sizes: [2, 3]\n")
    cfg = load_config(p)
    assert cfg.seed == 7 and cfg.detection.train_args["epochs"] == 3
    assert cfg.detection.train_args["batch"] == 32      # giữ mặc định
    assert cfg.intent.kernel_sizes == (2, 3)
