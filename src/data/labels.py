"""Convert raw source labels once, before duplicating labels for paired views."""
from numbers import Integral

HF_STARTER = "prithivMLmods/Deepfake-vs-Real"
FFPP = "FaceForensics++"
_FFPP_METHODS = {"manipulated", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"}


def binary_label(source, label):
    """Return 0 for real and 1 for fake. Reject ambiguous dataset conventions."""
    if source not in (HF_STARTER, FFPP):
        raise ValueError(f"Unregistered label convention for {source!r}")
    if source == FFPP and isinstance(label, str):
        if label == "original":
            return 0
        if label in _FFPP_METHODS:
            return 1
        raise ValueError("Unknown FF++ video group")
    if isinstance(label, bool) or not isinstance(label, Integral) or label not in (0, 1):
        raise ValueError("Expected an integer label of zero or one")
    label = int(label)
    if source == HF_STARTER:
        return 1 - label
    return label


def batch_labels(sources, raw_labels):
    """One source per raw sample. Supports mixed batches and CPU/GPU label tensors."""
    if hasattr(raw_labels, "tolist"):
        raw_labels = raw_labels.tolist()
    if isinstance(sources, str):
        sources = [sources] * len(raw_labels)
    return [binary_label(s, v) for s, v in zip(sources, raw_labels, strict=True)]
