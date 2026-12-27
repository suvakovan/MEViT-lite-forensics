import pytest
import torch

from src.data.labels import FFPP, HF_STARTER, batch_labels, binary_label


def test_dataset_specific_inversion():
    assert batch_labels(HF_STARTER, torch.tensor([0, 1])) == [1, 0]
    assert batch_labels(FFPP, [0, 1]) == [0, 1]
    assert batch_labels([FFPP, HF_STARTER, FFPP, HF_STARTER],
                        ["original", 0, "manipulated", 1]) == [0, 1, 1, 0]
    for method in ("Face2Face", "FaceSwap", "Deepfakes", "NeuralTextures"):
        assert binary_label(FFPP, method) == 1


def test_reject_unknown_sources_or_malformed_labels():
    for source, label in [(HF_STARTER, 2), ("other", 0), (FFPP, "unknown"),
                          (HF_STARTER, True), (HF_STARTER, 0.1)]:
        with pytest.raises(ValueError):
            binary_label(source, label)
    with pytest.raises(ValueError):
        batch_labels([FFPP], [0, 1])
