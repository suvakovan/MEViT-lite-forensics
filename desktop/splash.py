"""Offline branded HTML splash screen for ConvFormer-Nano.

Zero external fonts, zero remote URLs, zero fabricated progress percentages.
Displays real startup stages updated from desktop.launcher.
"""

from __future__ import annotations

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


def _read_logo_svg(logo_path: Path | None) -> str:
    if logo_path is not None and logo_path.is_file():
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
    logo_svg = _read_logo_svg(logo_path)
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
    background: radial-gradient(circle at 22% 18%, #162b4d 0%, #0b192c 55%, #07111f 100%);
    color: #e2e8f0;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; user-select: none;
  }}
  .card {{
    width: 520px; padding: 40px 42px 34px 42px; border-radius: 18px;
    background: rgba(11, 25, 44, 0.88);
    border: 1px solid rgba(34, 211, 238, 0.25);
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.55);
    text-align: center;
  }}
  .logo svg {{ width: 92px; height: 92px; display: block; margin: 0 auto 18px auto; }}
  h1 {{ font-size: 30px; font-weight: 800; letter-spacing: 0.02em; color: #f8fafc; }}
  .brand {{ font-size: 13px; color: #22d3ee; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; margin-top: 6px; }}
  .tagline {{ font-size: 15px; color: #c4b5fd; font-weight: 600; margin-top: 12px; }}
  .subtag {{ font-size: 12px; color: #94a3b8; margin-top: 4px; letter-spacing: 0.02em; }}
  .bar-track {{
    width: 100%; height: 4px; background: rgba(148, 163, 184, 0.2);
    border-radius: 999px; overflow: hidden; margin: 22px 0 18px 0; position: relative;
  }}
  .bar-indeterminate {{
    position: absolute; top: 0; left: -35%; width: 35%; height: 100%;
    background: linear-gradient(90deg, #8b5cf6, #22d3ee);
    border-radius: 999px;
    animation: slide 1.45s ease-in-out infinite;
  }}
  @keyframes slide {{
    0% {{ left: -35%; }}
    50% {{ left: 65%; }}
    100% {{ left: 100%; }}
  }}
  .status {{ font-size: 13.5px; font-weight: 600; color: #e2e8f0; min-height: 20px; margin-bottom: 14px; }}
  .stages {{ text-align: left; display: grid; gap: 6px; margin-top: 6px; padding: 0 18px; }}
  .stage {{ font-size: 12px; color: #64748b; display: flex; align-items: center; gap: 9px; }}
  .stage .dot {{ width: 7px; height: 7px; border-radius: 50%; background: #334155; display: inline-block; flex: 0 0 7px; }}
  .stage.active {{ color: #22d3ee; font-weight: 600; }}
  .stage.active .dot {{ background: #22d3ee; box-shadow: 0 0 8px rgba(34,211,238,0.85); }}
  .stage.done {{ color: #94a3b8; }}
  .stage.done .dot {{ background: #22c55e; }}
  .error-box {{
    display: none; margin-top: 16px; padding: 12px 14px; border-radius: 10px;
    background: rgba(185, 28, 28, 0.22); border: 1px solid #f87171;
    color: #fee2e2; font-size: 12px; text-align: left; line-height: 1.45;
  }}
  .ver {{ margin-top: 18px; font-size: 11px; color: #64748b; }}
</style>
</head>
<body>
  <div class="card">
    <div class="logo">{logo_svg}</div>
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
