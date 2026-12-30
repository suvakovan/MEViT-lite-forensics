"use strict";

let CSRF_TOKEN = "";
let API_URL = "http://127.0.0.1:8000";

async function bootstrapSession() {
  const res = await fetch("/api/session", { credentials: "same-origin" });
  const data = await res.json();
  CSRF_TOKEN = data.csrf_token || "";
  API_URL = data.api_url || API_URL;
  await refreshOverview();
}

function showPage(name) {
  document.querySelectorAll(".page").forEach(p => p.classList.add("hidden"));
  const target = document.getElementById("page-" + name);
  if (target) target.classList.remove("hidden");
  document.querySelectorAll("#nav button").forEach(b => {
    b.classList.toggle("active", b.dataset.page === name);
  });
  if (name === "overview") refreshOverview();
  if (name === "keys") refreshKeys();
  if (name === "usage") refreshUsage();
  if (name === "settings") refreshSettings();
}

function kpi(label, val, cls) {
  const div = document.createElement("div");
  div.className = "card";
  const l = document.createElement("div");
  l.className = "kpi-label";
  l.textContent = label;
  const v = document.createElement("div");
  v.className = "kpi-val" + (cls ? " " + cls : "");
  v.textContent = val;
  div.appendChild(l);
  div.appendChild(v);
  return div;
}

async function refreshOverview() {
  const res = await fetch("/api/overview", { credentials: "same-origin" });
  if (!res.ok) return;
  const d = await res.json();
  const root = document.getElementById("ov-kpis");
  root.innerHTML = "";
  const h = d.health || {};
  const u = d.usage || {};
  root.appendChild(kpi("API Status", (h.status || "offline").toUpperCase()));
  root.appendChild(kpi("Model Ready", h.model_ready ? "YES" : "NO"));
  root.appendChild(kpi("API Version", d.api_version));
  root.appendChild(kpi("Active Keys", String(u.active_keys_count || 0)));
  root.appendChild(kpi("Today's Requests", String(u.today_requests || 0)));
  root.appendChild(kpi("Remaining Quota", String(u.remaining_local_quota || 0)));
  root.appendChild(kpi("Avg Latency", (u.average_latency_ms || 0) + " ms"));
  root.appendChild(kpi("Provider", d.execution_provider));
  document.getElementById("ov-addr").textContent = d.api_address;
}

async function refreshKeys() {
  const res = await fetch("/api/keys", { credentials: "same-origin" });
  if (!res.ok) return;
  const d = await res.json();
  const tb = document.getElementById("keys-tbody");
  tb.innerHTML = "";
  if (!d.keys.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7; td.style.color = "#8b949e";
    td.textContent = "No API keys created yet.";
    tr.appendChild(td); tb.appendChild(tr); return;
  }
  for (const k of d.keys) {
    const tr = document.createElement("tr");
    const add = txt => { const td = document.createElement("td"); td.textContent = txt; tr.appendChild(td); };
    add(k.label);
    add(k.key_prefix + "...");
    const st = document.createElement("td");
    const b = document.createElement("span");
    b.className = "badge " + (k.is_active ? "ok" : "bad");
    b.textContent = k.revoked ? "Revoked" : (k.expired ? "Expired" : (k.is_active ? "Active" : "Inactive"));
    st.appendChild(b); tr.appendChild(st);
    add(`${k.today_requests} / ${k.daily_limit}`);
    add(String(k.requests_count));
    add(k.last_used_at || "Never");
    const act = document.createElement("td");
    if (k.is_active) {
      const rb = document.createElement("button");
      rb.className = "btn"; rb.textContent = "Rotate";
      rb.onclick = async () => {
        if (!confirm(`Rotate key "${k.label}"? The old key will stop working immediately.`)) return;
        const r = await fetch(`/api/keys/${k.id}/rotate`, { method: "POST", credentials: "same-origin", headers: { "X-CSRF-Token": CSRF_TOKEN } });
        const j = await r.json();
        if (j.key && j.key.raw_key) showCreatedKey(j.key.raw_key);
        refreshKeys();
      };
      const db = document.createElement("button");
      db.className = "btn danger"; db.textContent = "Revoke"; db.style.marginLeft = "6px";
      db.onclick = async () => {
        if (!confirm(`Revoke key "${k.label}" permanently?`)) return;
        await fetch(`/api/keys/${k.id}/revoke`, { method: "POST", credentials: "same-origin", headers: { "X-CSRF-Token": CSRF_TOKEN } });
        refreshKeys();
      };
      act.appendChild(rb); act.appendChild(db);
    } else { act.textContent = "-"; }
    tr.appendChild(act);
    tb.appendChild(tr);
  }
}

function showCreatedKey(raw) {
  document.getElementById("new-key-value").textContent = raw;
  document.getElementById("new-key-panel").classList.remove("hidden");
}

async function refreshUsage() {
  const res = await fetch("/api/overview", { credentials: "same-origin" });
  if (!res.ok) return;
  const d = await res.json();
  const u = d.usage || {};
  const root = document.getElementById("usage-kpis");
  root.innerHTML = "";
  root.appendChild(kpi("Today Requests", String(u.today_requests || 0)));
  root.appendChild(kpi("Image Requests", String(u.today_image_requests || 0)));
  root.appendChild(kpi("Video Requests", String(u.today_video_requests || 0)));
  root.appendChild(kpi("Failed Requests", String(u.today_failed_requests || 0)));
  root.appendChild(kpi("Avg Latency", (u.average_latency_ms || 0) + " ms"));
  // Simple local Canvas bar chart (no external charting CDN)
  const cv = document.getElementById("usage-chart");
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  const items = [
    ["Images", u.today_image_requests || 0],
    ["Videos", u.today_video_requests || 0],
    ["Failed", u.today_failed_requests || 0],
  ];
  const maxV = Math.max(1, ...items.map(i => i[1]));
  items.forEach(([lbl, val], idx) => {
    const x = 100 + idx * 190;
    const h = (val / maxV) * 140;
    ctx.fillStyle = "#f0f6fc";
    ctx.fillRect(x, 175 - h, 80, h);
    ctx.fillStyle = "#8b949e";
    ctx.font = "13px system-ui";
    ctx.fillText(lbl + " (" + val + ")", x, 198);
  });
}

async function refreshSettings() {
  const res = await fetch("/api/overview", { credentials: "same-origin" });
  if (!res.ok) return;
  const d = await res.json();
  const box = document.getElementById("settings-body");
  box.innerHTML = "";
  for (const [k, v] of [
    ["API Address", d.api_address],
    ["Execution Provider", d.execution_provider],
    ["Max Upload", d.max_upload_mb + " MiB"],
    ["Rate Limit", d.rate_limit_per_minute + " req/min/key"],
    ["Default Daily Quota", d.daily_limit_default + " req/day/key"],
    ["Desktop Version", d.desktop_version],
    ["API Version", d.api_version],
  ]) {
    const p = document.createElement("p");
    p.style.margin = "6px 0";
    p.textContent = `${k}: ${v}`;
    box.appendChild(p);
  }
}

document.querySelectorAll("#nav button").forEach(btn => {
  btn.onclick = () => showPage(btn.dataset.page);
});
document.getElementById("btn-refresh-ov").onclick = refreshOverview;
document.getElementById("btn-create-key").onclick = async () => {
  const label = document.getElementById("key-label").value.trim();
  const limit = parseInt(document.getElementById("key-limit").value, 10) || 100;
  const expRaw = document.getElementById("key-exp").value;
  if (!label) { alert("Enter a key label."); return; }
  const payload = { label, daily_limit: limit, expires_at: expRaw ? expRaw + "T23:59:59+00:00" : null };
  const r = await fetch("/api/keys", {
    method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-CSRF-Token": CSRF_TOKEN },
    body: JSON.stringify(payload),
  });
  const j = await r.json();
  if (j.key && j.key.raw_key) {
    showCreatedKey(j.key.raw_key);
    document.getElementById("key-label").value = "";
    refreshKeys();
  } else {
    alert(j.error || "Could not create key.");
  }
};
document.getElementById("btn-copy-key").onclick = async () => {
  const txt = document.getElementById("new-key-value").textContent;
  await navigator.clipboard.writeText(txt);
};
document.getElementById("btn-hide-key").onclick = () => {
  document.getElementById("new-key-value").textContent = "";
  document.getElementById("new-key-panel").classList.add("hidden");
};
document.getElementById("btn-pg-run").onclick = async () => {
  const key = document.getElementById("pg-key").value.trim();
  const file = document.getElementById("pg-file").files[0];
  const mode = document.getElementById("pg-mode").value;
  if (!key) { alert("Enter an API key."); return; }
  if (!file) { alert("Select an image or MP4."); return; }
  const fd = new FormData();
  fd.append("file", file);
  fd.append("mode", mode);
  fd.append("api_key", key);
  const st = document.getElementById("pg-status");
  st.textContent = "Running...";
  const t0 = performance.now();
  try {
    const resp = await fetch("/api/playground/analyze", {
      method: "POST",
      credentials: "same-origin",
      headers: { "X-CSRF-Token": CSRF_TOKEN },
      body: fd,
    });
    const ms = (performance.now() - t0).toFixed(1);
    const txt = await resp.text();
    st.textContent = `HTTP ${resp.status} (${ms} ms)`;
    try { document.getElementById("pg-output").textContent = JSON.stringify(JSON.parse(txt), null, 2); }
    catch { document.getElementById("pg-output").textContent = txt; }
  } catch (err) {
    st.textContent = "Error";
    document.getElementById("pg-output").textContent = String(err);
  }
};
document.getElementById("btn-pg-clear").onclick = () => {
  document.getElementById("pg-file").value = "";
  document.getElementById("pg-output").textContent = "No request submitted yet.";
  document.getElementById("pg-status").textContent = "Ready";
};
document.getElementById("btn-pg-copy").onclick = async () => {
  await navigator.clipboard.writeText(document.getElementById("pg-output").textContent);
};

bootstrapSession();
