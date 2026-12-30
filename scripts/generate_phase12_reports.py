"""Phase 12E.3 — Generate Academic Charts (>=250 DPI), Research PDF & Private Research Archive.

Reads verified docs/PHASE12_METRICS.json and eval_outputs/phase12_final/cpu_final.json
(when available) to produce:
  - 10 academic Matplotlib charts (>= 250 DPI) under eval_outputs/phase12_final/charts/
  - ReportLab PDF: eval_outputs/phase12_final/ConvFormer-Nano-Phase12-Research.pdf
  - Private research archive: dist/research/ConvFormer-Nano-Phase12-Research.zip
    (excludes raw datasets, images, DBs, model binaries, credentials, and private paths).

Zero fabricated ROC curves, confidence intervals, or per-sample predictions.
ZERO torch, torchvision, timm, or albumentations imports.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = REPO_ROOT / "docs" / "PHASE12_METRICS.json"
DEFAULT_OUT_DIR = REPO_ROOT / "eval_outputs" / "phase12_final"
DEFAULT_ZIP_PATH = REPO_ROOT / "dist" / "research" / "ConvFormer-Nano-Phase12-Research.zip"


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_confusion_matrix_math(m: dict) -> dict[str, float]:
    tn, fp, fn, tp = int(m["tn"]), int(m["fp"]), int(m["fn"]), int(m["tp"])
    total = tn + fp + fn + tp
    acc = (tp + tn) / total * 100.0
    prec = tp / (tp + fp) * 100.0 if (tp + fp) else 0.0
    rec = tp / (tp + fn) * 100.0 if (tp + fn) else 0.0
    spec = tn / (tn + fp) * 100.0 if (tn + fp) else 0.0
    bacc = (rec + spec) / 2.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) * 100.0 if (fp + tn) else 0.0
    fnr = fn / (fn + tp) * 100.0 if (fn + tp) else 0.0
    return {
        "accuracy": acc, "balanced_accuracy": bacc, "precision": prec,
        "recall": rec, "f1": f1, "specificity": spec, "fpr": fpr, "fnr": fnr,
    }


def generate_charts(metrics: dict, out_dir: Path, cpu_final: dict | None = None) -> list[Path]:
    cdir = out_dir / "charts"
    cdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 260, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    c_sp, c_tta, c_lf = "#4c78a8", "#2b5c8f", "#d29922"
    c_c23, c_c40 = "#3fb950", "#e45756"
    paths: list[Path] = []

    def _save(fig, name: str):
        p = cdir / name
        fig.tight_layout()
        fig.savefig(p, dpi=260)
        plt.close(fig)
        paths.append(p)

    img = metrics["image_metrics_pct"]
    vid = metrics["video_metrics_pct"]

    # 1. Image performance comparison
    keys = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]
    lbls = ["Accuracy", "Bal. Acc.", "Precision", "Recall", "F1", "ROC-AUC"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.bar(x - 0.19, [img["single_pass_overall"][k] for k in keys], 0.38, label="Single-Pass (thr=0.88)", color=c_sp)
    ax.bar(x + 0.19, [img["flip_tta_overall"][k] for k in keys], 0.38, label="Flip-TTA (thr=0.74)", color=c_tta)
    ax.set_xticks(x); ax.set_xticklabels(lbls); ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage (%)"); ax.set_title("FF++ Image Validation Performance (n=3,518, Reported External)")
    ax.legend(); _save(fig, "01_image_performance.png")

    # 2. Video performance comparison
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.bar(x - 0.26, [vid["single_pass_overall"][k] for k in keys], 0.26, label="Fast / Single-Pass (0.48)", color=c_sp)
    ax.bar(x, [vid["flip_tta_overall"][k] for k in keys], 0.26, label="Balanced / Flip-TTA (0.58)", color=c_tta)
    ax.bar(x + 0.26, [vid["low_fpr_flip_tta_overall"][k] for k in keys], 0.26, label="Conservative / Low-FPR (0.79)", color=c_lf)
    ax.set_xticks(x); ax.set_xticklabels(lbls); ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage (%)"); ax.set_title("FF++ Video Group Performance (440 groups, pre-extracted crops)")
    ax.legend(fontsize=8); _save(fig, "02_video_performance.png")

    # 3. c23 vs c40 robustness (Flip-TTA)
    rkeys = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    for ax, title, d23, d40 in (
        (axes[0], "Image Flip-TTA (thr=0.74)", img["flip_tta_c23"], img["flip_tta_c40"]),
        (axes[1], "Video Flip-TTA (thr=0.58)", vid["flip_tta_c23"], vid["flip_tta_c40"]),
    ):
        ax.bar(x - 0.19, [d23[k] for k in rkeys], 0.38, label="c23 (HQ)", color=c_c23)
        ax.bar(x + 0.19, [d40[k] for k in rkeys], 0.38, label="c40 (LQ)", color=c_c40)
        ax.set_xticks(x); ax.set_xticklabels(lbls, rotation=20); ax.set_ylim(0, 105)
        ax.set_title(title); ax.legend(fontsize=8)
    axes[0].set_ylabel("Percentage (%)")
    fig.suptitle("Compression Robustness: c23 vs c40 (Reported External)", y=1.01)
    _save(fig, "03_c23_vs_c40_robustness.png")

    # 4. Image vs Video comparison (Flip-TTA)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.bar(x - 0.19, [img["flip_tta_overall"][k] for k in keys], 0.38, label="Image Flip-TTA (n=3,518)", color="#72b7b2")
    ax.bar(x + 0.19, [vid["flip_tta_overall"][k] for k in keys], 0.38, label="Video Flip-TTA (440 groups)", color=c_tta)
    ax.set_xticks(x); ax.set_xticklabels(lbls); ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage (%)"); ax.set_title("Image vs Video Group Aggregation (Flip-TTA)")
    ax.legend(); _save(fig, "04_image_vs_video.png")

    # 5. Flip-TTA trade-off deltas (pp)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    d_img = [img["flip_tta_overall"][k] - img["single_pass_overall"][k] for k in keys]
    d_vid = [vid["flip_tta_overall"][k] - vid["single_pass_overall"][k] for k in keys]
    ax.bar(x - 0.19, d_img, 0.38, label="Image (Flip-TTA minus SP)", color="#4c78a8")
    ax.bar(x + 0.19, d_vid, 0.38, label="Video (Flip-TTA minus SP)", color="#f58518")
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Delta (percentage points)"); ax.set_title("Flip-TTA Effect Relative to Single-Pass")
    ax.legend(); _save(fig, "05_flip_tta_tradeoff.png")

    # 6. Low-FPR trade-off (Video Flip-TTA)
    tk = ["precision", "recall", "specificity", "fpr", "fnr", "f1"]
    tl = ["Precision", "Recall", "Specificity", "FPR", "FNR", "F1"]
    tx = np.arange(len(tk))
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.bar(tx - 0.19, [vid["flip_tta_overall"][k] for k in tk], 0.38, label="Balanced (thr=0.58)", color=c_tta)
    ax.bar(tx + 0.19, [vid["low_fpr_flip_tta_overall"][k] for k in tk], 0.38, label="Conservative / Low-FPR (thr=0.79)", color=c_lf)
    ax.set_xticks(tx); ax.set_xticklabels(tl); ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage (%)"); ax.set_title("Video Low-FPR Threshold Trade-Off (c40 Recall = 44.32%)")
    ax.legend(); _save(fig, "06_low_fpr_tradeoff.png")

    # 7. Confusion matrices from verified counts
    cm_specs = [
        ("Image SP (0.88)", img["single_pass_overall"]),
        ("Image Flip-TTA (0.74)", img["flip_tta_overall"]),
        ("Video SP (0.48)", vid["single_pass_overall"]),
        ("Video Flip-TTA (0.58)", vid["flip_tta_overall"]),
        ("Video Low-FPR (0.79)", vid["low_fpr_flip_tta_overall"]),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.0))
    for ax, (title, m) in zip(axes, cm_specs):
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for r in range(2):
            for c in range(2):
                val = mat[r, c]
                ax.text(c, r, str(val), ha="center", va="center", color="white" if val > mat.max() * 0.55 else "black", fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred R", "Pred F"], fontsize=7)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True R", "True F"], fontsize=7)
        ax.set_title(title, fontsize=8)
    fig.suptitle("Verified Confusion Matrices (FF++ Validation, Reported External)", y=1.03)
    _save(fig, "07_confusion_matrices.png")

    # 8. Historical aggregate drift (Cell 60)
    hd = metrics["historical_drift_review"]
    d_lbls = ["Max Image\nMetric Drift", "Max Overall\nROC-AUC Drift", "Max c23/c40\nROC-AUC Drift"]
    d_vals = [hd["max_image_metric_drift_pp"], hd["max_overall_roc_auc_drift_pp"], hd["max_compression_roc_auc_drift_pp"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.bar(d_lbls, d_vals, color=["#e45756", "#f58518", "#d29922"])
    for b, v in zip(bars, d_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f} pp", ha="center", fontsize=8)
    ax.set_ylabel("Absolute Difference (percentage points)")
    ax.set_title("Historical vs Current Aggregate Drift (Status: REVIEW_REQUIRED)")
    _save(fig, "08_historical_drift.png")

    # 9 & 10. CPU Latency & Memory comparison (Phase 12A vs Phase 12F actual host data)
    h12a = metrics["historical_phase12a_baseline_ms"]
    sc_names = ["Img SP", "Img TTA", "Vid-8 SP", "Vid-8 TTA"]
    vals_12a = [h12a["single_pass_mean_ms"], h12a["flip_tta_mean_ms"], h12a["video_8frames_no_tta_mean_ms"], h12a["video_8frames_flip_tta_mean_ms"]]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    sx = np.arange(4)
    if cpu_final and cpu_final.get("rows"):
        rows = cpu_final["rows"]
        skeys = ("single_image_no_tta", "single_image_flip_tta", "video_8frames_no_tta", "video_8frames_flip_tta")
        v_bal = [next(r["mean_ms"] for r in rows if r["profile"] == "balanced_4t" and r["scenario"] == k) for k in skeys]
        v_perf = [next(r["mean_ms"] for r in rows if r["profile"] == "performance_8t" and r["scenario"] == k) for k in skeys]
        ax.bar(sx - 0.26, vals_12a, 0.26, label="Phase 12A Hist. Mean (4t)", color="#9d9d9d")
        ax.bar(sx, v_bal, 0.26, label="Phase 12F Balanced (4t)", color=c_sp)
        ax.bar(sx + 0.26, v_perf, 0.26, label="Phase 12F Performance (8t)", color=c_c23)
    else:
        ax.bar(sx, vals_12a, 0.4, label="Phase 12A Baseline Mean (4t)", color="#9d9d9d")
    ax.set_xticks(sx); ax.set_xticklabels(sc_names)
    ax.set_ylabel("Mean Inference Latency (ms)")
    ax.set_title("CPU Inference Latency: Phase 12A Historical vs Phase 12F (i5-13450HX)")
    ax.legend(fontsize=8); _save(fig, "09_cpu_latency_comparison.png")

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    mem_labels = ["12A Baseline\n(4t)"]
    mem_vals = [h12a["peak_process_mib"]]
    if cpu_final and cpu_final.get("rows"):
        rows = cpu_final["rows"]
        for lbl, pk in (("12F Auto", "automatic"), ("12F PowerSaver", "power_saver_2t"), ("12F Balanced", "balanced_4t"), ("12F Perf (8t)", "performance_8t")):
            hit = next((r["peak_ram_mib"] for r in rows if r["profile"] == pk), None)
            if hit is not None:
                mem_labels.append(lbl)
                mem_vals.append(hit)
    bars = ax.bar(mem_labels, mem_vals, color="#4c78a8")
    for b, v in zip(bars, mem_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_ylabel("Peak Process RSS (MiB)")
    ax.set_title("Peak Process Memory Comparison (i5-13450HX)")
    _save(fig, "10_memory_usage_comparison.png")

    return paths


def generate_pdf(metrics: dict, chart_paths: list[Path], out_pdf: Path, cpu_final: dict | None = None) -> Path:
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("CFNTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0d1117"), spaceAfter=6)
    h2_st = ParagraphStyle("CFNH2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1f2328"), spaceBefore=10, spaceAfter=4)
    body_st = ParagraphStyle("CFNBody", parent=styles["BodyText"], fontSize=9.0, leading=12.5)
    small_st = ParagraphStyle("CFNSmall", parent=styles["BodyText"], fontSize=7.8, leading=10.5, textColor=colors.HexColor("#57606a"))

    doc = SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm)
    story = [
        Paragraph("ConvFormer-Nano v1.1.0 — Phase 12 Research &amp; Optimization Report", title_st),
        Paragraph("Powered by QuantaConvViT (Compact MEViT-B4 + 3 Frozen SRM Filters) | Academic Release Candidate", body_st),
        Spacer(1, 8),
        Paragraph(
            f"<b>Status:</b> release_candidate &nbsp;|&nbsp; <b>production_approved:</b> false &nbsp;|&nbsp; "
            f"<b>public_distribution_approved:</b> false &nbsp;|&nbsp; <b>target_laptop_benchmark_passed:</b> false<br/>"
            f"<b>Generated (UTC):</b> {datetime.now(timezone.utc).isoformat()}<br/>"
            f"<b>Model SHA-256:</b> {metrics['protected_artifacts']['mevit_int8.onnx']}",
            small_st,
        ),
        Paragraph("1. Abstract &amp; Provenance", h2_st),
        Paragraph(
            "This report consolidates Phase 12 CPU optimization, numerical fidelity, and validation evidence for "
            "ConvFormer-Nano v1.1.0 without retraining, recalibrating, or requantizing the INT8 ONNX model. "
            "Kaggle Cells 51–60 validation metrics are recorded as <b>REPORTED_EXTERNAL</b> evidence; Phase 8 "
            "archive hashes and Phase 12A–12F CPU benchmarks are <b>LOCALLY_VERIFIED / LOCALLY_REPRODUCED</b> "
            "on Intel Core i5-13450HX (NOT certifying target Intel Core i5-1135G7).",
            body_st,
        ),
        Paragraph("2. Key Verified Validation Metrics (FF++, Pre-Extracted Crops, Reported External)", h2_st),
    ]

    img = metrics["image_metrics_pct"]
    vid = metrics["video_metrics_pct"]
    tbl_data = [
        ["Evaluation", "Thr", "Acc %", "Bal Acc %", "Prec %", "Rec %", "F1 %", "ROC-AUC %"],
        ["Image Single-Pass (n=3,518)", "0.88", f"{img['single_pass_overall']['accuracy']:.2f}", f"{img['single_pass_overall']['balanced_accuracy']:.2f}", f"{img['single_pass_overall']['precision']:.2f}", f"{img['single_pass_overall']['recall']:.2f}", f"{img['single_pass_overall']['f1']:.2f}", f"{img['single_pass_overall']['roc_auc']:.2f}"],
        ["Image Flip-TTA (n=3,518)", "0.74", f"{img['flip_tta_overall']['accuracy']:.2f}", f"{img['flip_tta_overall']['balanced_accuracy']:.2f}", f"{img['flip_tta_overall']['precision']:.2f}", f"{img['flip_tta_overall']['recall']:.2f}", f"{img['flip_tta_overall']['f1']:.2f}", f"{img['flip_tta_overall']['roc_auc']:.2f}"],
        ["Video Fast / SP (440 grps)", "0.48", f"{vid['single_pass_overall']['accuracy']:.2f}", f"{vid['single_pass_overall']['balanced_accuracy']:.2f}", f"{vid['single_pass_overall']['precision']:.2f}", f"{vid['single_pass_overall']['recall']:.2f}", f"{vid['single_pass_overall']['f1']:.2f}", f"{vid['single_pass_overall']['roc_auc']:.2f}"],
        ["Video Balanced / TTA (440 grps)", "0.58", f"{vid['flip_tta_overall']['accuracy']:.2f}", f"{vid['flip_tta_overall']['balanced_accuracy']:.2f}", f"{vid['flip_tta_overall']['precision']:.2f}", f"{vid['flip_tta_overall']['recall']:.2f}", f"{vid['flip_tta_overall']['f1']:.2f}", f"{vid['flip_tta_overall']['roc_auc']:.2f}"],
        ["Video Low-FPR / TTA (440 grps)", "0.79", f"{vid['low_fpr_flip_tta_overall']['accuracy']:.2f}", f"{vid['low_fpr_flip_tta_overall']['balanced_accuracy']:.2f}", f"{vid['low_fpr_flip_tta_overall']['precision']:.2f}", f"{vid['low_fpr_flip_tta_overall']['recall']:.2f}", f"{vid['low_fpr_flip_tta_overall']['f1']:.2f}", f"{vid['low_fpr_flip_tta_overall']['roc_auc']:.2f}"],
    ]
    t = Table(tbl_data, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#161b22")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d7de")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
    ]))
    story.append(t)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>AI-Generated Positive-Only Recall (REPORTED_EXTERNAL):</b> FLUX1_dev 105/105, SDXL 72/72, combined 177/177 (100% recall, 0 FN). "
        "ROC-AUC, specificity, and overall accuracy are intentionally omitted for this positive-only subset.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Engine Parity (Kaggle, same INT8 model &amp; runtime, REPORTED_EXTERNAL):</b> 7,390/7,390 exact numerical agreement "
        "(0.0 max logit/prob/feature error, 0 verdict disagreements). This is numerical parity, NOT 100% classification accuracy.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Historical Reproducibility (Cell 60):</b> REVIEW_REQUIRED. Max image metric drift 0.2841 pp, max overall ROC-AUC drift 0.0012 pp, "
        "max compression ROC-AUC drift 0.0055 pp. Root cause UNCONFIRMED; historical per-sample INT8 parity NOT ESTABLISHED.",
        body_st,
    ))
    story.append(PageBreak())
    story.append(Paragraph("3. Research &amp; CPU Benchmark Charts", h2_st))
    for cp in chart_paths:
        story.append(Paragraph(cp.name, small_st))
        story.append(RLImage(str(cp), width=16.8 * cm, height=8.2 * cm, kind="proportional"))
        story.append(Spacer(1, 6))

    doc.build(story)
    return out_pdf


def build_research_archive(out_dir: Path, zip_path: Path) -> dict:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    include_docs = [
        "PHASE12_FINAL_REPORT.md",
        "CPU_OPTIMIZATION_REPORT.md",
        "NUMERICAL_PARITY_REPORT.md",
        "CLASSIFICATION_PERFORMANCE.md",
        "VIDEO_PERFORMANCE.md",
        "HISTORICAL_REPRODUCIBILITY.md",
        "PHASE12_LIMITATIONS.md",
        "V1_1_RELEASE_NOTES.md",
        "PHASE12_METRICS.json",
    ]
    manifest_lines: list[str] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in include_docs:
            p = REPO_ROOT / "docs" / name
            if p.is_file():
                zf.write(p, arcname=f"docs/{name}")
                manifest_lines.append(f"{_sha256_file(p)}  docs/{name}")
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".png", ".pdf", ".json", ".csv", ".md"):
                rel = p.relative_to(out_dir).as_posix()
                zf.write(p, arcname=f"eval/{rel}")
                manifest_lines.append(f"{_sha256_file(p)}  eval/{rel}")
        zf.writestr("SHA256SUMS.txt", "\n".join(manifest_lines) + "\n")
    return {"zip_path": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": _sha256_file(zip_path), "files": len(manifest_lines) + 1}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--zip_path", type=Path, default=DEFAULT_ZIP_PATH)
    args = p.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    # Verify confusion matrix math before generating any charts
    for lbl, blk in (
        ("img_sp", metrics["image_metrics_pct"]["single_pass_overall"]),
        ("img_tta", metrics["image_metrics_pct"]["flip_tta_overall"]),
        ("vid_sp", metrics["video_metrics_pct"]["single_pass_overall"]),
        ("vid_tta", metrics["video_metrics_pct"]["flip_tta_overall"]),
        ("vid_lf", metrics["video_metrics_pct"]["low_fpr_flip_tta_overall"]),
    ):
        calc = verify_confusion_matrix_math(blk)
        if abs(calc["accuracy"] - blk["accuracy"]) > 0.01:
            raise RuntimeError(f"Confusion matrix accuracy mismatch for {lbl}: {calc['accuracy']} vs {blk['accuracy']}")

    cpu_final_path = out_dir / "cpu_final.json"
    cpu_final = json.loads(cpu_final_path.read_text(encoding="utf-8")) if cpu_final_path.is_file() else None
    chart_paths = generate_charts(metrics, out_dir, cpu_final=cpu_final)
    pdf_path = generate_pdf(metrics, chart_paths, out_dir / "ConvFormer-Nano-Phase12-Research.pdf", cpu_final=cpu_final)
    arch = build_research_archive(out_dir, args.zip_path.resolve())
    print(json.dumps({"charts": len(chart_paths), "pdf_bytes": pdf_path.stat().st_size, "archive": arch}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
