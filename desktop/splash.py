"""Offline branded HTML splash screen for ConvFormer-Nano.

Zero external fonts, zero remote URLs, zero fabricated progress percentages.
Displays real startup stages updated from desktop.launcher.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

from desktop import ARCH_BRAND, OFFICIAL_TAGLINE, PRODUCT_NAME, PRODUCT_VERSION, SUPPORTING_TAGLINE

STARTUP_STAGES = (
    "Checking application resources",
    "Verifying AI model",
    "Preparing CPU inference",
    "Initializing local workspace",
    "Starting dashboard",
)


def _read_logo_markup(logo_path: Path | None) -> str:
    # Prefer logo.png (custom brand icon) embedded offline as base64 data URI; fall back to logo.svg.
    if logo_path is not None:
        png_candidate = logo_path if logo_path.suffix.lower() == ".png" else logo_path.with_name("logo.png")
        if png_candidate.is_file():
            b64 = base64.b64encode(png_candidate.read_bytes()).decode("ascii")
            return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(PRODUCT_NAME)} Logo" width="96" height="96"/>'
        if logo_path.is_file():
            svg = logo_path.read_text(encoding="utf-8", errors="ignore").strip()
            if svg.startswith("<svg"):
                return svg
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="96" height="96">'
        '<rect x="6" y="6" width="116" height="116" rx="26" fill="#0B192C" stroke="#22D3EE" stroke-width="4"/>'
        '<rect x="44" y="44" width="40" height="40" rx="8" fill="none" stroke="#8B5CF6" stroke-width="4"/>'
        '<circle cx="64" cy="64" r="8" fill="#22D3EE"/>'
        '</svg>'
    )


def render_splash_html(logo_path: Path | None = None, initial_stage: str = STARTUP_STAGES[0]) -> str:
    logo_html = _read_logo_markup(logo_path)
    safe_stage = html.escape(initial_stage)
    stages_html = "".join(
        f'<div class="stage" id="stage-{idx}"><span class="dot"></span>{html.escape(label)}</div>'
        for idx, label in enumerate(STARTUP_STAGES)
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(PRODUCT_NAME)} v{html.escape(PRODUCT_VERSION)}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    height: 100%; width: 100%;
    background: radial-gradient(circle at 50% 0%, #161b22 0%, #0d1117 55%, #010409 100%);
    color: #f0f6fc;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; user-select: none;
  }}
  .card {{
    width: 520px; padding: 40px 42px 34px 42px; border-radius: 16px;
    background: #161b22;
    border: 1px solid #30363d;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.72);
    text-align: center;
  }}
  .logo svg, .logo img {{
    width: 104px; height: 104px; display: block; margin: 0 auto 18px auto;
    border-radius: 22px; object-fit: contain;
    box-shadow: 0 0 0 1px #30363d, 0 10px 28px rgba(0, 0, 0, 0.55);
  }}
  h1 {{ font-size: 30px; font-weight: 800; letter-spacing: 0.015em; color: #f0f6fc; }}
  .brand {{ font-size: 12px; color: #c9d1d9; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; margin-top: 6px; }}
  .tagline {{ font-size: 15px; color: #f0f6fc; font-weight: 600; margin-top: 12px; }}
  .subtag {{ font-size: 12px; color: #8b949e; margin-top: 4px; letter-spacing: 0.02em; }}
  .bar-track {{
    width: 100%; height: 3px; background: #21262d;
    border-radius: 999px; overflow: hidden; margin: 22px 0 18px 0; position: relative;
  }}
  .bar-indeterminate {{
    position: absolute; top: 0; left: -35%; width: 35%; height: 100%;
    background: linear-gradient(90deg, #6e7681, #f0f6fc, #6e7681);
    border-radius: 999px;
    animation: slide 1.45s ease-in-out infinite;
  }}
  @keyframes slide {{
    0% {{ left: -35%; }}
    50% {{ left: 65%; }}
    100% {{ left: 100%; }}
  }}
  .status {{ font-size: 13.5px; font-weight: 600; color: #f0f6fc; min-height: 20px; margin-bottom: 14px; }}
  .stages {{ text-align: left; display: grid; gap: 6px; margin-top: 6px; padding: 0 18px; }}
  .stage {{ font-size: 12px; color: #6e7681; display: flex; align-items: center; gap: 9px; }}
  .stage .dot {{ width: 7px; height: 7px; border-radius: 50%; background: #30363d; display: inline-block; flex: 0 0 7px; }}
  .stage.active {{ color: #f0f6fc; font-weight: 600; }}
  .stage.active .dot {{ background: #f0f6fc; box-shadow: 0 0 8px rgba(240,246,252,0.8); }}
  .stage.done {{ color: #8b949e; }}
  .stage.done .dot {{ background: #3fb950; }}
  .error-box {{
    display: none; margin-top: 16px; padding: 12px 14px; border-radius: 10px;
    background: #361417; border: 1px solid #f85149;
    color: #ffdcd7; font-size: 12px; text-align: left; line-height: 1.45;
  }}
  .ver {{ margin-top: 18px; font-size: 11px; color: #6e7681; }}
</style>
</head>
<body>
  <div class="card">
    <div class="logo">{logo_html}</div>
    <h1>{html.escape(PRODUCT_NAME)}</h1>
    <div class="brand">Powered by {html.escape(ARCH_BRAND)}</div>
    <div class="tagline">{html.escape(OFFICIAL_TAGLINE)}</div>
    <div class="subtag">{html.escape(SUPPORTING_TAGLINE)}</div>
    <div class="bar-track" id="loader-track"><div class="bar-indeterminate"></div></div>
    <div class="status" id="status-text">{safe_stage}…</div>
    <div class="stages">{stages_html}</div>
    <div class="error-box" id="error-box"></div>
    <div class="ver">v{html.escape(PRODUCT_VERSION)} &middot; Offline CPU &middot; Localhost Only</div>
  </div>
<script>
  window.setStage = function(index, text) {{
    var s = document.getElementById("status-text");
    if (s && text) s.textContent = text + "…";
    for (var i = 0; i < {len(STARTUP_STAGES)}; i++) {{
      var el = document.getElementById("stage-" + i);
      if (!el) continue;
      el.className = "stage" + (i < index ? " done" : (i === index ? " active" : ""));
    }}
  }};
  window.showError = function(msg) {{
    var t = document.getElementById("loader-track");
    if (t) t.style.display = "none";
    var s = document.getElementById("status-text");
    if (s) {{ s.textContent = "Startup failed"; s.style.color = "#fca5a5"; }}
    var box = document.getElementById("error-box");
    if (box) {{ box.style.display = "block"; box.textContent = msg; }}
  }};
  window.setStage(0, {initial_stage!r});
</script>
</body>
</html>
"""
