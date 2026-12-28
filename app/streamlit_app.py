from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.face_crop import crop_face, detector
from src.data.media import frames
from src.data.augmentations import preprocess_for_onnx, preprocess_tta_pair_for_onnx
from src.db.db_helper import ROOT, save_maps, save_pdf
from src.explain.integrity import inspect_bytes, metadata_description
from src.explain.gradcam_ela import gradcam, ela, png
from src.report.pdf_generator import report


@st.cache_resource
def load_model(receipt):
    metrics = json.loads(receipt)
    raw = (ROOT / "models/mevit_int8.onnx").read_bytes()
    if (
        sha256(raw).hexdigest() != metrics["sha256"]
        or not abs(metrics["fp32_auc"] - metrics["int8_auc"]) < 0.01
        or not abs(metrics["flip_fp32_auc"] - metrics["flip_int8_auc"]) < 0.01
    ):
        raise ValueError("Invalid validation receipt")
    import torch
    from src.explain.tail import load_tail

    packed = (ROOT / "models/gradcam_tail.pt.gz").read_bytes()
    if sha256(packed).hexdigest() != metrics["tail_sha256"]:
        raise ValueError("Grad-CAM artifact mismatch")
    torch.set_num_threads(4)
    tail = load_tail(packed, raw)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"]), tail


def predict(engine, crop, flip):
    x = preprocess_tta_pair_for_onnx(crop) if flip else preprocess_for_onnx(crop)
    logits, maps = engine.run(None, {"rgb": x})
    if not np.isfinite(logits).all() or not np.isfinite(maps).all():
        raise ValueError("Nonfinite output")
    p = (1 / (1 + np.exp(-np.clip(logits, -80, 80)))).mean()
    return float(p), x, maps


def analyze(raw, video, flip, receipt):
    crops = []
    count = 0
    with detector() as engine:
        for frame in frames(raw, video):
            count += 1
            face = crop_face(frame, engine)
            if face is not None:
                crops.append((count, face))
    if not crops:
        return None
    if not receipt:
        st.image(crops[0][1], caption="1.3× crop")
        raise FileNotFoundError("Validated weights missing")
    model, tail = load_model(receipt)
    results = [predict(model, c, flip) for _, c in crops]
    p = float(np.mean([v[0] for v in results]))
    i = min(range(len(results)), key=lambda j: abs(results[j][0] - p))
    index, crop = crops[i]
    _, batch, fmap = results[i]
    images = [
        png(crop),
        png(gradcam(crop, batch, fmap, tail, p >= 0.5)),
        png(ela(crop)),
    ]
    detail = f"Faces in {len(crops)}/{count} samples. Showing sample {index}. Flip averaging: {flip}."
    return p, images, detail, [v[0] for v in results]


def export_pdf(row_id, pdf):
    try:
        save_pdf(row_id, pdf)
    except Exception:
        st.session_state["export_failed"] = True


def main():
    st.set_page_config(page_title="Optimized MEViT", layout="wide")
    st.title("Optimized MEViT")
    st.caption(
        "Local CPU • Analysis automatically saves two face maps and a SQLite record. Export also saves a PDF."
    )
    file = st.file_uploader(
        "Choose an image or short MP4", type=["jpg", "jpeg", "png", "webp", "mp4"]
    )
    flip = st.checkbox("Average horizontal flips")
    if file is None:
        st.session_state.pop("scan", None)
        return
    raw = file.getvalue()
    digest, meta = inspect_bytes(raw)
    st.code(digest, language=None)
    st.json(meta)
    st.caption(
        metadata_description(meta) + " Metadata never determines the model verdict."
    )
    receipt_path = ROOT / "models/validated.json"
    receipt = receipt_path.read_text() if receipt_path.is_file() else ""
    key = (file.name, digest, flip, receipt)
    if st.session_state.get("scan", {}).get("key") != key:
        st.session_state.pop("scan", None)
        try:
            result = analyze(raw, file.name.lower().endswith(".mp4"), flip, receipt)
        except FileNotFoundError:
            st.warning("Validated local model files are missing. No verdict issued.")
            return
        except Exception:
            st.error(
                "Media decoding, model validation or inference failed. No verdict issued."
            )
            return
        if result is None:
            st.warning("No human face detected in the sampled input. Analysis stopped.")
            return
        p, images, detail, scores = result
        label = "FAKE" if p >= 0.5 else "REAL"
        try:
            row_id = save_maps(file.name, digest, label, p, images[1], images[2])
        except Exception:
            st.error(
                "Cannot save maps or SQLite record. Check local write permissions."
            )
            return
        st.session_state.scan = dict(key=key, result=result, label=label, row_id=row_id)
    scan = st.session_state.scan
    p, images, detail, scores = scan["result"]
    label = scan["label"]
    confidence = max(p, 1 - p)
    st.metric(label, f"{confidence:.1%} model confidence")
    st.caption(
        detail
        + " Uncalibrated estimate. Grad-CAM uses a differentiable approximation of the quantized model."
    )
    if len(scores) > 1:
        st.write("Fake probabilities for samples with faces", scores)
    for col, title, image in zip(
        st.columns(3), ("Context crop", "Grad-CAM", "ELA / Q90"), images
    ):
        col.image(image, caption=title)
    if "pdf" not in scan:
        scan["pdf"] = report(file.name, digest, meta, label, confidence, images, detail)
    st.download_button(
        "Export PDF",
        scan["pdf"],
        "mevit.pdf",
        "application/pdf",
        on_click=export_pdf,
        args=(scan["row_id"], scan["pdf"]),
    )
    if st.session_state.pop("export_failed", False):
        st.error("Local PDF storage failed. Check permissions and export again.")


if __name__ == "__main__":
    main()
