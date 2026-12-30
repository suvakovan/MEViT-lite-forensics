"""ConvFormer-Nano Inference REST API Server (127.0.0.1:8000, Phase 13A–13G).

ZERO administrative key-management routes are mounted on this application.
ZERO torch, torchvision, timm, or albumentations imports.
Offline interactive /docs and /redoc (no external CDN dependencies).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import html
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
import uvicorn

from src.api import API_DESCRIPTION, API_TITLE, API_VERSION
from src.api.config import APISettings, load_api_settings
from src.api.errors import APIError, error_response
from src.api.inference_service import ForensicInferenceService
from src.api.rate_limiter import BoundedInferenceQueue, SlidingWindowRateLimiter
from src.api.routes import analyze, health, model


def _build_offline_docs_html(title: str, openapi_url: str, mode: str = "docs") -> str:
    safe_title = html.escape(title)
    heading = "Interactive API Explorer" if mode == "docs" else "API Schema Reference"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{safe_title} — {heading}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --bdr:#30363d; --txt:#f0f6fc; --mut:#8b949e; --acc:#58a6ff; --ok:#3fb950; --bad:#f85149; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,"Segoe UI",sans-serif; background:var(--bg); color:var(--txt); line-height:1.5; }}
  header {{ background:var(--card); border-bottom:1px solid var(--bdr); padding:16px 24px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
  header h1 {{ margin:0; font-size:1.15rem; }}
  .badge {{ font-size:.72rem; border:1px solid var(--bdr); border-radius:999px; padding:2px 10px; color:var(--mut); }}
  main {{ max-width:1080px; margin:24px auto; padding:0 20px 60px; }}
  .auth {{ background:var(--card); border:1px solid var(--bdr); border-radius:10px; padding:14px 16px; display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:20px; }}
  input, select, button {{ font:inherit; border-radius:6px; border:1px solid var(--bdr); background:#0d1117; color:var(--txt); padding:7px 11px; }}
  button {{ background:#21262d; cursor:pointer; font-weight:600; }}
  button:hover {{ border-color:var(--txt); }}
  button.primary {{ background:#f0f6fc; color:#0d1117; border-color:#f0f6fc; }}
  .ep {{ background:var(--card); border:1px solid var(--bdr); border-radius:10px; margin-bottom:14px; overflow:hidden; }}
  .ep-head {{ padding:12px 16px; display:flex; gap:12px; align-items:center; border-bottom:1px solid var(--bdr); }}
  .method {{ font-size:.75rem; font-weight:800; padding:3px 8px; border-radius:5px; text-transform:uppercase; }}
  .get {{ background:#1f3a2a; color:var(--ok); }}
  .post {{ background:#1f2f46; color:var(--acc); }}
  .path {{ font-family:ui-monospace,Consolas,monospace; font-weight:600; }}
  .ep-body {{ padding:12px 16px; font-size:.9rem; color:var(--mut); }}
  pre {{ background:#090d13; border:1px solid var(--bdr); border-radius:8px; padding:12px; overflow:auto; font-size:.82rem; color:#c9d1d9; max-height:360px; }}
  a {{ color:var(--acc); }}
</style>
</head>
<body>
<header>
  <div><h1>{safe_title} <span class="badge">v{API_VERSION}</span> <span class="badge">100% Offline Docs</span></h1></div>
  <div style="display:flex;gap:12px;font-size:.85rem;">
    <a href="/docs">Docs</a>
    <a href="/redoc">ReDoc</a>
    <a href="{html.escape(openapi_url)}">openapi.json</a>
  </div>
</header>
<main>
  <div class="auth">
    <label for="ak"><strong>Authorize (X-API-Key):</strong></label>
    <input id="ak" type="password" placeholder="cfn_live_..." style="min-width:290px;" autocomplete="off"/>
    <button id="saveKey" class="primary">Authorize</button>
    <button id="clrKey">Clear</button>
    <span id="authState" class="badge">Not set (kept in memory only)</span>
  </div>
  <div id="content">Loading local OpenAPI specification...</div>
</main>
<script>
let API_KEY = "";
const IS_DOCS = {("true" if mode == "docs" else "false")};
document.getElementById("saveKey").onclick = () => {{
  API_KEY = document.getElementById("ak").value.trim();
  document.getElementById("authState").textContent = API_KEY ? "Authorized (memory only)" : "Not set";
}};
document.getElementById("clrKey").onclick = () => {{
  API_KEY = ""; document.getElementById("ak").value = "";
  document.getElementById("authState").textContent = "Not set";
}};
function el(tag, attrs, text) {{
  const n = document.createElement(tag);
  if (attrs) for (const [k,v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}}
fetch("{html.escape(openapi_url)}").then(r => r.json()).then(spec => {{
  const root = document.getElementById("content");
  root.innerHTML = "";
  const intro = el("p", {{style:"color:#8b949e;margin-top:0;"}}, spec.info.description || "");
  root.appendChild(intro);
  for (const [p, ops] of Object.entries(spec.paths || {{}})) {{
    for (const [m, op] of Object.entries(ops)) {{
      const card = el("div", {{class:"ep"}});
      const head = el("div", {{class:"ep-head"}});
      head.appendChild(el("span", {{class:`method ${{m}}`}}, m));
      head.appendChild(el("span", {{class:"path"}}, p));
      head.appendChild(el("span", {{style:"color:#8b949e;font-size:.86rem;"}}, op.summary || op.operationId || ""));
      card.appendChild(head);
      const body = el("div", {{class:"ep-body"}});
      if (op.description) body.appendChild(el("p", null, op.description));
      if (IS_DOCS && m === "get" && p !== "/") {{
        const btn = el("button", {{class:"primary"}}, "Try " + m.toUpperCase());
        const out = el("pre", null, "Click Try to call endpoint.");
        btn.onclick = async () => {{
          const hdrs = API_KEY ? {{"X-API-Key": API_KEY}} : {{}};
          try {{
            const resp = await fetch(p, {{headers: hdrs}});
            const txt = await resp.text();
            out.textContent = `HTTP ${{resp.status}}\n` + txt;
          }} catch (err) {{ out.textContent = String(err); }}
        }};
        body.appendChild(btn); body.appendChild(out);
      }} else if (IS_DOCS && m === "post") {{
        const row = el("div", {{style:"display:flex;gap:8px;flex-wrap:wrap;align-items:center;"}});
        const fi = el("input", {{type:"file"}});
        const sel = el("select");
        for (const md of ["balanced", "fast", "conservative"]) sel.appendChild(el("option", {{value:md}}, md));
        const btn = el("button", {{class:"primary"}}, "Execute");
        const out = el("pre", null, "Select file and click Execute.");
        btn.onclick = async () => {{
          if (!fi.files[0]) {{ out.textContent = "Please choose a file first."; return; }}
          const fd = new FormData(); fd.append("file", fi.files[0]);
          const hdrs = API_KEY ? {{"X-API-Key": API_KEY}} : {{}};
          try {{
            const resp = await fetch(`${{p}}?mode=${{encodeURIComponent(sel.value)}}`, {{method:"POST", headers:hdrs, body:fd}});
            if ((resp.headers.get("content-type") || "").includes("application/pdf")) {{
              out.textContent = `HTTP ${{resp.status}} — PDF generated (${{resp.headers.get("content-length") || "binary"}} bytes).`;
            }} else {{
              out.textContent = `HTTP ${{resp.status}}\n` + await resp.text();
            }}
          }} catch (err) {{ out.textContent = String(err); }}
        }};
        row.appendChild(fi); row.appendChild(sel); row.appendChild(btn);
        body.appendChild(row); body.appendChild(out);
      }} else {{
        body.appendChild(el("pre", null, JSON.stringify({{parameters: op.parameters || [], responses: Object.keys(op.responses || {{}})}}, null, 2)));
      }}
      card.appendChild(body);
      root.appendChild(card);
    }}
  }}
}}).catch(err => {{ document.getElementById("content").textContent = "Failed to load OpenAPI spec: " + err; }});
</script>
</body>
</html>"""


def create_api_app(settings: APISettings | None = None) -> FastAPI:
    cfg = settings or load_api_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.inference_service.close()

    app = FastAPI(
        title=API_TITLE,
        description=API_DESCRIPTION,
        version=API_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.inference_service = ForensicInferenceService(cfg)
    app.state.rate_limiter = SlidingWindowRateLimiter(cfg.rate_limit_per_minute, window_seconds=60.0)
    app.state.unauth_limiter = SlidingWindowRateLimiter(cfg.unauth_rate_limit_per_minute, window_seconds=60.0)
    app.state.inference_queue = BoundedInferenceQueue(cfg.max_concurrent_inference, cfg.max_queue_size)

    # Restrictive explicit-origin CORS only (never wildcard with credentials)
    if cfg.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["X-API-Key", "Content-Type"],
        )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(APIError)
    async def handle_api_error(_request: Request, exc: APIError):
        return error_response(exc.status_code, exc.code, exc.message, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation(_request: Request, _exc: RequestValidationError):
        return error_response(422, "VALIDATION_ERROR", "Invalid request parameters or missing file field.")

    @app.exception_handler(Exception)
    async def handle_unexpected(_request: Request, _exc: Exception):
        return error_response(500, "INTERNAL_ERROR", "An unexpected internal error occurred.")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs", status_code=307)

    @app.get("/docs", include_in_schema=False)
    def offline_docs() -> HTMLResponse:
        return HTMLResponse(_build_offline_docs_html(API_TITLE, "/openapi.json", mode="docs"))

    @app.get("/redoc", include_in_schema=False)
    def offline_redoc() -> HTMLResponse:
        return HTMLResponse(_build_offline_docs_html(API_TITLE, "/openapi.json", mode="redoc"))

    app.include_router(health.router)
    app.include_router(model.router)
    app.include_router(analyze.router)
    return app


app = create_api_app()


def main() -> None:
    cfg = load_api_settings()
    uvicorn.run(
        create_api_app(cfg),
        host="127.0.0.1",
        port=cfg.api_port,
        workers=1,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
