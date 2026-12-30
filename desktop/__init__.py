"""ConvFormer-Nano Desktop Application Package (Phase 11A).

Offline-first Windows CPU desktop wrapper combining PyWebView (Edge WebView2),
the existing Torch-free Streamlit forensic dashboard, ONNX Runtime CPU inference,
SQLite history, and ReportLab PDF export.
"""

PRODUCT_NAME = "ConvFormer-Nano"
PRODUCT_VERSION = "1.1.0"
WINDOW_TITLE = "ConvFormer-Nano v1.1.0"
ARCH_BRAND = "QuantaConvViT"
OFFICIAL_TAGLINE = "Attention Alone Is Not Enough."
SUPPORTING_TAGLINE = "Convolution Sees. Attention Connects. Residuals Reveal."
UNDERLYING_MODEL = "Compact MEViT-B4 + SRM"
PRODUCT_CATEGORY = "Offline AI Face Forensics"
APP_USER_MODEL_ID = "QuantaConvViT.ConvFormerNano.1.1"

FORBIDDEN_RUNTIME_PACKAGES = (
    "torch",
    "torchvision",
    "timm",
    "tensorflow",
    "albumentations",
    "transformers",
    "onnxruntime-gpu",
)

REQUIRED_DESKTOP_MODULES = (
    "numpy",
    "cv2",
    "onnxruntime",
    "streamlit",
    "reportlab",
    "PIL",
)
