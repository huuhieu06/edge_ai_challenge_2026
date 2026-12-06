import pytest

torch = pytest.importorskip("torch")

from edge_ai.models.textcnn import TextCNN, count_params


def test_textcnn_output_shape_and_size():
    m = TextCNN(vocab_size=263, num_classes=5, pad_idx=0)
    out = m(torch.randint(0, 263, (4, 19)))
    assert out.shape == (4, 5)
    assert count_params(m) == 35_845          # khớp notebook gốc
