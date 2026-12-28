from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from src.explain.integrity import metadata_description
from reportlab.pdfgen.canvas import Canvas


def report(name, digest, metadata, verdict, confidence, images, detail):
    buf = BytesIO()
    page = Canvas(buf, pagesize=A4)
    page.setTitle("MEViT | Local analysis")
    page.setFillColorRGB(0.06, 0.19, 0.26)
    page.setFont("Helvetica-Bold", 22)
    page.drawString(38, 780, "Optimized MEViT")
    page.setFont("Helvetica", 11)
    page.drawString(
        38, 748, "File   " + "".join(c for c in name if c.isprintable())[:65]
    )
    page.drawString(38, 720, "SHA-256")
    page.setFont("Courier", 10)
    page.drawString(38, 702, digest)
    page.setFont("Helvetica", 11)
    page.setFont("Helvetica", 9)
    summary = (metadata_description(metadata)
               + " | Provenance unverified | Keywords: "
               + (", ".join(metadata["keywords"]) or "none"))
    for i, line in enumerate(simpleSplit(summary, "Helvetica", 9, 515)):
        page.drawString(38, 675 - 12 * i, line)

    for i, (tag, value) in enumerate(metadata["exif"].items()):
        page.drawString(38, 252 - i * 15, f"{tag}  {value[:70]}")
    page.drawString(
        38,
        170,
        "Grad-CAM uses a differentiable approximation at the final EfficientNet block.",
    )
    page.setFont("Helvetica-Bold", 18)
    page.drawString(38, 615, f"{verdict}    {confidence:.1%} model confidence")
    page.setFont("Helvetica", 10)
    page.drawString(38, 588, detail)
    for i, (title, raw) in enumerate(
        zip(("Context crop", "Grad-CAM", "ELA / Q90"), images, strict=True)
    ):
        x = 38 + 176 * i
        page.drawImage(ImageReader(BytesIO(raw)), x, 390, 165, 165)
        page.drawString(x, 368, title)
    page.drawString(
        38,
        305,
        "Model scores are uncalibrated. Maps and metadata alone cannot establish authenticity.",
    )
    page.drawString(
        38,
        285,
        "For video, maps describe one sampled face. Identities are not tracked across frames.",
    )
    page.showPage()
    page.save()
    return buf.getvalue()
