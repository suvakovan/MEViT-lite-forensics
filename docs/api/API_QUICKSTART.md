# API Quickstart (Zero Terminal Commands Required)

1. Double-click **`ConvFormer-API-Launcher.pyw`** (or `run_api_windows.bat`).
2. The **Developer Console** opens automatically at `http://127.0.0.1:8001`.
3. Open **API Keys** → enter a label → click **Create API Key** → click **Copy Key**.
4. Open **API Playground** → paste key (memory only) → select image or MP4 → pick mode → click **Analyze**.
5. View real JSON response, latency, status code, and threshold margin.

## Integration Examples (Use Environment Variables for Keys)

### Python
```python
import os, requests

resp = requests.post(
    "http://127.0.0.1:8000/v1/analyze",
    params={"mode": "balanced"},
    headers={"X-API-Key": os.environ["CFN_API_KEY"]},
    files={"file": open("sample.jpg", "rb")},
    timeout=60,
)
print(resp.status_code, resp.json())
```

### JavaScript / TypeScript
```ts
const fd = new FormData();
fd.append("file", fileInput.files[0]);
const res = await fetch("http://127.0.0.1:8000/v1/analyze?mode=balanced", {
  method: "POST",
  headers: { "X-API-Key": "<YOUR_API_KEY>" },
  body: fd,
});
console.log(await res.json());
```

### cURL
```bash
curl -X POST "http://127.0.0.1:8000/v1/analyze?mode=balanced" \
  -H "X-API-Key: <YOUR_API_KEY>" \
  -F "file=@sample.jpg"
```
