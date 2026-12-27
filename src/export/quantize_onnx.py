"""Export candidates and approve only the exact bytes that passed validation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from sklearn.metrics import roc_auc_score
import torch
from src.models.compact_mevit import CompactMEViT
from src.explain.tail import save_tail


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def export(model, folder):
    folder.mkdir(parents=True, exist_ok=True)
    fp, quant = folder / "mevit_fp32.onnx", folder / "mevit_int8.onnx"
    names = ["rgb", "logit", "feat_map"]
    model.cpu().eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 224, 224),
        str(fp),
        opset_version=17,
        input_names=names[:1],
        output_names=names[1:],
        dynamic_axes={n: {0: "batch"} for n in names},
        dynamo=False,
    )
    quantize_dynamic(
        str(fp),
        str(quant),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )
    # Export a differentiable FP32 tail for offline Grad-CAM. No duplicate backbone.
    sample = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        _, fmap = model(sample)
    traced = torch.jit.trace(model.tail, (sample, fmap))
    save_tail(traced, fp, quant, folder / "gradcam_tail.pt.gz")
    return fp, quant


@torch.inference_mode()
def validate(model, fp, quant, x, y):
    if (
        x.shape != (len(y), 3, 224, 224)
        or x.dtype != np.float32
        or y.ndim != 1
        or set(y.tolist()) != {0, 1}
    ):
        raise ValueError("Need both classes and float32 NCHW RGB crops")
    a, b = session(fp), session(quant)
    metrics = {"n": len(y), "sha256": sha256(quant.read_bytes()).hexdigest()}
    for use_flip in (False, True):
        scores, compressed = [], []
        for crop in x:
            batch = np.stack([crop, crop[:, :, ::-1]] if use_flip else [crop])
            if not (0 <= batch.min() <= batch.max() <= 1):
                raise ValueError("Expected RGB in [0,1]")
            ref = model(torch.from_numpy(batch))
            outputs = a.run(None, {"rgb": batch})
            for expected, actual in zip(ref, outputs, strict=True):
                np.testing.assert_allclose(
                    expected.numpy(), actual, rtol=1e-5, atol=1e-4, equal_nan=False
                )
            for result, dest in (
                (outputs, scores),
                (b.run(None, {"rgb": batch}), compressed),
            ):
                if not all(np.isfinite(v).all() for v in result):
                    raise ValueError("Nonfinite ONNX output")
                dest.append((1 / (1 + np.exp(-np.clip(result[0], -80, 80)))).mean())
        auc, int_auc = (roc_auc_score(y, s) for s in (scores, compressed))
        if not abs(auc - int_auc) < 0.01:
            raise ValueError(f"AUC gate failed (flip={use_flip}): {auc} vs {int_auc}")
        prefix = "flip_" if use_flip else ""
        metrics[prefix + "fp32_auc"] = float(auc)
        metrics[prefix + "int8_auc"] = float(int_auc)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--backbone", default="efficientnet_b4")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = CompactMEViT(args.backbone)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    )
    folder = Path("models")
    receipt = folder / "validated.json"
    receipt.unlink(missing_ok=True)
    fp, quant = export(model, folder)
    with np.load(args.validation, allow_pickle=False) as data:
        metrics = validate(model, fp, quant, data["x"], data["y"])
    metrics["tail_sha256"] = sha256(
        (folder / "gradcam_tail.pt.gz").read_bytes()
    ).hexdigest()
    receipt.write_text(json.dumps(metrics, indent=2))
    print(metrics)
