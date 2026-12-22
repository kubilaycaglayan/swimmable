"""Run inside the review API container against its disposable database and disabled sibling.

  docker compose -p swimmable-phase5 -f /tmp/swimmable-phase5-compose.yaml exec -T api \
    python /tests/integration_mobile_inference.py

Never run this against production: it creates test sessions, evidence and upload jobs.
"""
import json
from datetime import datetime, timezone
import os
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from backend.db import connection

ENABLED = "http://127.0.0.1:8000"
DISABLED = "http://disabled:8000"
PROXY = "http://proxy"
PREFIX = "/api/admin/mobile-inference"


def request(base, path, data=None, headers=None, method=None):
    req = urllib.request.Request(base + path, data=data, headers=headers or {}, method=method)
    try:
        response = urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.status, response.headers, response.read()


def login(base):
    body = json.dumps({"username": os.environ["ADMIN_USERNAME"], "password": os.environ["ADMIN_PASSWORD"]}).encode()
    status, headers, raw = request(base, "/api/admin/login", body, {"Content-Type": "application/json"})
    assert status == 200, status
    value = json.loads(raw)
    expires = datetime.fromisoformat(value["expiresAt"])
    assert 0 < (expires - datetime.now(timezone.utc)).total_seconds() <= 604800
    cookie = next(item.split(";", 1)[0] for item in headers.get_all("Set-Cookie") if item.startswith("swimmable_session="))
    assert "HttpOnly" in next(item for item in headers.get_all("Set-Cookie") if item.startswith("swimmable_session="))
    return value, {"Cookie": cookie, "X-CSRF-Token": value["csrf"]}


def multipart(parts):
    boundary = "phase5-check-" + uuid.uuid4().hex
    body = b""
    for name, value, filename in parts:
        disposition = f'Content-Disposition: form-data; name="{name}"'
        if filename:
            disposition += f'; filename="{filename}"'
        body += f"--{boundary}\r\n{disposition}\r\n\r\n".encode() + value + b"\r\n"
    return body + f"--{boundary}--\r\n".encode(), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


account, auth = login(ENABLED)
assert account["extension"]["title"] == "Mobile Inference"
assert "choices" not in account["extension"]
paths = ["/manifest", "/files/entry.js", "/files/ncnn-worker-mt.wasm", "/models/segformer_b0_step1_448.ncnn.param", "/diagnostics/" + str(uuid.uuid4())]
for base in [ENABLED, DISABLED, PROXY]:
    for path in paths:
        assert request(base, PREFIX + path)[0] == 401, (base, path)
    assert request(base, PREFIX + "/diagnostics", b"")[0] == 401
print("anonymous private delivery and diagnostics: 401")

for base in [ENABLED, PROXY]:
    for path in paths[:4]:
        status, headers, data = request(base, PREFIX + path, headers=auth)
        assert status == 200, (base, path, status)
        assert "no-store" in headers["Cache-Control"]
        if path != "/manifest":
            assert headers["X-Content-Type-Options"] == "nosniff"
            assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
        if base == PROXY:
            assert headers["Cross-Origin-Opener-Policy"] == "same-origin"
            assert headers["Cross-Origin-Embedder-Policy"] == "require-corp"
assert set(json.loads(request(ENABLED, PREFIX + "/manifest", headers=auth)[2])) == {"version", "ncnn"}
for path in ["/files/01-reference.jpg", "/files/02-original.HEIC", "/models/segformer-b0-step1-448.onnx", "/progress/" + str(uuid.uuid4())]:
    assert request(ENABLED, PREFIX + path, headers=auth)[0] == 404, path
assert not list(Path("/opt/trial").glob("*.jpg")) and not list(Path("/opt/trial").glob("*.HEIC"))
assert not any(b"swmRuntimeTrace" in path.read_bytes() for path in Path("/opt/trial").glob("*.js"))
print("authenticated runtime/model delivery, removed fixtures/progress/ONNX and tracing: PASS")

payload = {"schema": "mobile-1", "diagnostic_id": str(uuid.uuid4()), "session_id": str(uuid.uuid4()), "batch": 1,
           "events": [{"name": "runtime", "data": {"build": "phase5-review", "runtime": "mt", "threads": 2}}]}
body, content = multipart([("payload", json.dumps(payload).encode(), None)])
assert request(ENABLED, PREFIX + "/diagnostics", body, content)[0] == 401
assert request(ENABLED, PREFIX + "/diagnostics", body, {**content, "Cookie": auth["Cookie"]})[0] == 403
assert request(ENABLED, PREFIX + "/diagnostics", body, {**content, **auth})[0] == 202
assert request(ENABLED, PREFIX + "/diagnostics", body, {**content, **auth})[0] == 409
status, _, receipt = request(ENABLED, PREFIX + "/diagnostics/" + payload["diagnostic_id"], headers=auth)
assert status == 200 and json.loads(receipt)["payload"] == payload
with connection() as db:
    row = db.execute("SELECT payload,artifacts FROM mobile_inference_diagnostics WHERE id=%s", (payload["diagnostic_id"],)).fetchone()
assert row["payload"] == payload and row["artifacts"] == {}
for parts in [
    [("payload", json.dumps({**payload, "events": [{"name": "window"}]}).encode(), None)],
    [("payload", b"{", None)],
    [("payload", json.dumps(payload).encode(), None), ("frame", b"image", "frame.jpg")],
    [("payload", ("x" * 32768).encode(), None)],
]:
    body, content = multipart(parts)
    status, _, response = request(ENABLED, PREFIX + "/diagnostics", body, {**content, **auth})
    assert status in (400, 413), (status, response)
assert not (Path(os.environ["PRIVATE_STORE"]) / "mobile-inference-diagnostics").exists()
print("compact payload-only diagnostics, CSRF, deduplication and PostgreSQL receipt: PASS")

disabled_account, disabled_auth = login(DISABLED)
assert "extension" not in disabled_account
for path in paths:
    assert request(DISABLED, PREFIX + path, headers=disabled_auth)[0] == 404
assert request(DISABLED, PREFIX + "/diagnostics", b"", disabled_auth)[0] == 404
for base, credentials in [(ENABLED, auth), (DISABLED, disabled_auth)]:
    image = Path("/fixtures/01-reference.jpg").read_bytes()
    body, content = multipart([("image", image, "phase5-reference.jpg")])
    status, _, response = request(base, "/api/admin/photos", body, {**content, **credentials})
    assert status == 202, (status, response)
    job_id = json.loads(response)["job_id"]
    assert request(base, "/api/admin/jobs/" + job_id, headers=credentials)[0] == 200
    assert request(base, "/api/admin/logout", b"", credentials)[0] == 200
    assert request(base, "/api/admin/session", headers=credentials)[0] == 401
    assert request(base, PREFIX + "/files/entry.js", headers=credentials)[0] == 401
print("kill switch, login, legacy Upload 202/job polling, logout invalidation: PASS")
with connection() as db:
    jobs = db.execute("SELECT count(*) AS n FROM prediction_jobs WHERE state IN ('queued','completed')").fetchone()["n"]
assert jobs >= 1
print("mobile inference integration: ALL CHECKS PASSED")
