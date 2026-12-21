from __future__ import annotations
import hashlib
import hmac
import io
import ipaddress
import logging
import os
import secrets
import shutil
import uuid
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile
from PIL import Image, UnidentifiedImageError
from pillow_heif import register_heif_opener
from psycopg.types.json import Jsonb
from .db import connection, migrate, wait_for_db
from .scoring import POLICY, bands, score

register_heif_opener()
TZ = ZoneInfo("Europe/Istanbul")
STORE = Path(os.environ.get("PRIVATE_STORE", "/private"))
MAX_UPLOAD = 20 * 1024 * 1024
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
logger = logging.getLogger(__name__)


def fail(code: str, status: int = 400):
    raise HTTPException(status, detail={"code": code})


def iso(value):
    return value.isoformat() if value else None


def session(request: Request, csrf: str | None = None):
    token = request.cookies.get("swimmable_session", "")
    digest = hashlib.sha256(token.encode()).hexdigest()
    with connection() as db:
        row = db.execute("SELECT csrf_token FROM sessions WHERE token_hash=%s AND expires_at > now()", (digest,)).fetchone()
    if not row:
        fail("unauthorized", 401)
    if csrf is not None and not hmac.compare_digest(row["csrf_token"], csrf):
        fail("csrf_invalid", 403)
    return row


def capture_time(image: Image.Image):
    try:
        exif = image.getexif()
        photo_exif = exif.get_ifd(34665) if 34665 in exif else exif
        raw = photo_exif.get(36867)
    except (OSError, TypeError, ValueError):
        raw = None
    if not raw:
        return datetime.now(TZ).astimezone(timezone.utc), False, True
    try:
        value = datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S")
        sub = photo_exif.get(37521)
        if sub:
            value = value.replace(microsecond=int((str(sub) + "000000")[:6]))
        offset = photo_exif.get(36881)
        if offset:
            sign = 1 if str(offset)[0] == "+" else -1
            hours, minutes = map(int, str(offset)[1:].split(":"))
            if hours > 14 or minutes > 59:
                raise ValueError("invalid offset")
            value = value.replace(tzinfo=timezone(sign * timedelta(hours=hours, minutes=minutes)))
            assumed = False
        else:
            value = value.replace(tzinfo=TZ)
            assumed = True
        return value.astimezone(timezone.utc), assumed, False
    except (ValueError, OverflowError, TypeError, OSError):
        return datetime.now(TZ).astimezone(timezone.utc), False, True


@app.on_event("startup")
def startup():
    STORE.joinpath("originals").mkdir(parents=True, exist_ok=True)
    wait_for_db()
    migrate()


def recent_prediction_group(db):
    latest = db.execute("""SELECT ph.captured_at FROM predictions p JOIN photos ph ON ph.id=p.photo_id
        ORDER BY ph.captured_at DESC,p.id DESC LIMIT 1""").fetchone()
    if not latest:
        return []
    return db.execute("""SELECT DISTINCT ON (p.photo_id) p.*,ph.captured_at
        FROM predictions p JOIN photos ph ON ph.id=p.photo_id
        WHERE ph.captured_at BETWEEN %s - interval '3 minutes' AND %s
        ORDER BY p.photo_id,p.id DESC""", (latest["captured_at"], latest["captured_at"])).fetchall()


def highest_waviness_prediction(group):
    return max(group, key=lambda item: (item["waviness"], item["id"])) if group else None


@app.get("/api/health")
def health():
    with connection() as db:
        db.execute("SELECT 1")
    return {"status": "ok"}


@app.get("/api/today")
def today():
    now = datetime.now(timezone.utc)
    today_local = now.astimezone(TZ).date()
    with connection() as db:
        obs = {kind: db.execute("SELECT * FROM source_observations WHERE source=%s ORDER BY measured_at DESC, id DESC LIMIT 1", (kind,)).fetchone() for kind in ("air", "sea")}
        prediction = highest_waviness_prediction(recent_prediction_group(db))
        result = None
        if prediction and all(obs.values()):
            result = score(prediction["waviness"], obs["sea"]["temperature_c"], obs["air"]["temperature_c"])
            db.execute("""INSERT INTO score_revisions(policy_version, air_observation_id, sea_observation_id, prediction_id, score, policy_snapshot)
                VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""", (POLICY.version, obs["air"]["id"], obs["sea"]["id"], prediction["id"], result, Jsonb(asdict(POLICY))))
    def serialize_obs(row):
        return None if not row else {"value": row["temperature_c"], "measured_at": iso(row["measured_at"]), "retrieved_at": iso(row["retrieved_at"]), "station": row["station"], "stale": now - row["measured_at"] > timedelta(hours=24)}
    wave = None if not prediction else {"value": prediction["waviness"], "captured_at": iso(prediction["captured_at"]), "stale": now - prediction["captured_at"] > timedelta(hours=24), "previous_day": prediction["captured_at"].astimezone(TZ).date() != today_local, "preview_url": f"/api/wave-preview/{prediction['id']}" if Path(prediction["input_path"]).is_file() else None}
    return {"today": today_local.isoformat(), "fetched_at": iso(now), "timezone": "Europe/Istanbul", "air": serialize_obs(obs["air"]), "sea": serialize_obs(obs["sea"]), "wave": wave, "bands": bands(prediction["waviness"] if prediction else None, obs["sea"]["temperature_c"] if obs["sea"] else None, obs["air"]["temperature_c"] if obs["air"] else None), "score": result, "score_old_inputs": bool(result is not None and (wave["stale"] or wave["previous_day"] or any(now - row["measured_at"] > timedelta(hours=24) for row in obs.values()))), "policy_version": POLICY.version}


@app.get("/api/wave-preview/{prediction_id}")
def wave_preview(prediction_id: int):
    with connection() as db:
        prediction = highest_waviness_prediction(recent_prediction_group(db))
    if not prediction or prediction["id"] != prediction_id:
        fail("preview_not_found", 404)
    model_inputs = (STORE / "model-inputs").resolve()
    path = Path(prediction["input_path"]).resolve()
    if not path.is_relative_to(model_inputs) or path.suffix.lower() != ".jpg" or not path.is_file():
        fail("preview_not_found", 404)
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400, immutable"})


def tools_enabled():
    return os.environ.get("MOBILE_TRIAL") == "1"


def account_response(response: Response, csrf: str):
    # Non-secret navigation hint only. Every private request checks the HttpOnly session.
    response.set_cookie("signed_in", "1", secure=True, samesite="strict", max_age=604800, path="/")
    response.headers["Cache-Control"] = "private, no-store"
    result = {"csrf": csrf, "storage": {"prefix": "swimmable-mobile-", "database": "swimmable-mobile-models"}}
    if tools_enabled():
        build = os.environ.get("APP_BUILD", "local")
        result["extension"] = {
            "title": "Experiments", "choices": ["Start guided session", "Manual tests"],
            "build": build, "url": f"/api/admin/mobile-inference/files/entry.js?v={build}",
        }
    return result


def require_tools(request: Request, csrf: str | None = None):
    session(request, csrf)
    if not tools_enabled():
        fail("unavailable", 404)


@app.get("/api/admin/mobile-inference/files/{name}")
def private_file(name: str, request: Request):
    require_tools(request)
    path = Path("/opt/trial") / name
    fixture_types = {
        "01-reference.jpg": "image/jpeg", "02-original.HEIC": "image/heic",
        "03-small.jpg": "image/jpeg", "04-no-water.jpg": "image/jpeg",
        "05-heic-020.HEIC": "image/heic", "06-heic-030.HEIC": "image/heic",
        "07-heic-040.HEIC": "image/heic", "08-heic-050.HEIC": "image/heic",
        "09-heic-070.HEIC": "image/heic", "10-heic-090.HEIC": "image/heic",
        "11-heic-100.HEIC": "image/heic",
    }
    if path.parent != Path("/opt/trial") or (path.suffix not in (".js", ".wasm", ".css") and name not in fixture_types) or not path.is_file():
        fail("unavailable", 404)
    return FileResponse(path, media_type=fixture_types.get(name), headers={"Cache-Control": "private, no-store",
                                      "Cross-Origin-Resource-Policy": "same-origin",
                                      "X-Content-Type-Options": "nosniff"})


@app.post("/api/admin/login")
async def login(request: Request, response: Response):
    body = await request.json()
    username = str(body.get("username", ""))
    password = str(body.get("password", ""))
    raw_ip = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "")
    try:
        ip = str(ipaddress.ip_address(raw_ip))
    except ValueError:
        ip = request.client.host if request.client else "unknown"
    secret = os.environ["SESSION_SECRET"].encode()
    ip_hash = hmac.new(secret, ip.encode(), hashlib.sha256).hexdigest()
    with connection() as db:
        db.execute("DELETE FROM login_attempts WHERE attempted_at < now() - interval '1 day'")
        count = db.execute("SELECT count(*) AS n FROM login_attempts WHERE ip_hash=%s AND success=false AND attempted_at > now() - interval '15 minutes'", (ip_hash,)).fetchone()["n"]
        if count >= 5:
            fail("login_throttled", 429)
        expected = os.environ["ADMIN_PASSWORD"]
        # A PBKDF2 digest is derived before constant-time comparison; no plaintext comparison.
        salt = hashlib.sha256(secret + b"admin-password").digest()
        supplied_hash = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310000)
        expected_hash = hashlib.pbkdf2_hmac("sha256", expected.encode(), salt, 310000)
        valid = hmac.compare_digest(username, os.environ["ADMIN_USERNAME"]) and hmac.compare_digest(supplied_hash, expected_hash)
        db.execute("INSERT INTO login_attempts(ip_hash,success) VALUES (%s,%s)", (ip_hash, valid))
    if not valid:
        fail("invalid_credentials", 401)
    with connection() as db:
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        db.execute("INSERT INTO sessions(token_hash,csrf_token,expires_at) VALUES (%s,%s,now() + interval '7 days')", (hashlib.sha256(token.encode()).hexdigest(), csrf))
    response.set_cookie("swimmable_session", token, httponly=True, secure=True, samesite="strict", max_age=604800, path="/api/admin")
    return account_response(response, csrf)


@app.get("/api/admin/session")
def check_session(request: Request, response: Response):
    session_row = session(request)
    token = request.cookies.get("swimmable_session", "")
    return account_response(response, session_row["csrf_token"])


MOBILE_MODELS = {
    "segmenter": ("segformer-b0-step1-448.onnx", "MOBILE_SEGMENTER", "96410800203e3f19b7dab26980ea6413f6f9369bb868e23bfa7f14eca6681fda"),
    "regressor": ("regressor-fast-v2.2.onnx", "MOBILE_REGRESSOR", "a1a8f65500d88debe2980c900ccc55b2b8b6d46f6492d3b3ddf2a6b7ad3eb8e4"),
}

MOBILE_NCNN_MODELS = {
    "segmenter_param": ("segformer_b0_step1_448.ncnn.param", "MOBILE_NCNN_SEG_PARAM", "423a2b93c992409ef231374cfd58a048bebbec9e8e236fedfca03832d5ae414c"),
    "segmenter_bin": ("segformer_b0_step1_448.ncnn.bin", "MOBILE_NCNN_SEG_BIN", "0a00a08b8888f889947a1707fa1ebeaf520132a850b8ebc7a448f764683ca54e"),
    "regressor_param": ("regressor_fast_v2.2.ncnn.param", "MOBILE_NCNN_REG_PARAM", "aecabdebe5e266ce9cacd3afc3f503b641cf13ed35789529cfd0545d9a0f0656"),
    "regressor_bin": ("regressor_fast_v2.2.ncnn.bin", "MOBILE_NCNN_REG_BIN", "61fad07b19d648acfc8278c2b9d02ad68ebb5b6ab9f7313ae1d1fa768d659a8b"),
}


def mobile_model_config(env_name: str, default_hash: str):
    path = Path(os.environ.get(env_name, ""))
    if not path.is_file():
        fail("model_unavailable", 503)
    return path, os.environ.get(f"{env_name}_SHA256", default_hash)


def optional_mobile_model_config(env_name: str, default_hash: str):
    raw = os.environ.get(env_name, "")
    if not raw:
        return None
    path = Path(raw)
    if not path.is_file():
        return None
    return path, os.environ.get(f"{env_name}_SHA256", default_hash)


@app.get("/api/admin/mobile-inference/manifest")
def mobile_inference_manifest(request: Request, response: Response):
    require_tools(request)
    response.headers["Cache-Control"] = "private, no-store"
    models = {}
    for role, (name, env_name, default_hash) in MOBILE_MODELS.items():
        found = optional_mobile_model_config(env_name, default_hash)
        if found is None:
            models = {}
            break
        path, digest = found
        models[role] = {
            "url": f"/api/admin/mobile-inference/models/{name}",
            "sha256": digest,
            "bytes": path.stat().st_size,
            "checkpoint": os.environ.get(f"{env_name}_CHECKPOINT", path.stem),
        }
    ncnn_models = {}
    for role, (name, env_name, default_hash) in MOBILE_NCNN_MODELS.items():
        path, digest = mobile_model_config(env_name, default_hash)
        ncnn_models[role] = {
            "url": f"/api/admin/mobile-inference/models/{name}",
            "sha256": digest,
            "bytes": path.stat().st_size,
            "checkpoint": path.name.replace(".ncnn.param", "").replace(".ncnn.bin", ""),
        }
    payload = {"version": os.environ.get("MOBILE_MODEL_VERSION", "fast-v2.2"), "ncnn": ncnn_models}
    if models:
        payload["models"] = models
    return payload


@app.get("/api/admin/mobile-inference/models/{model_name}")
def mobile_inference_model(model_name: str, request: Request):
    require_tools(request)
    all_models = list(MOBILE_MODELS.values()) + list(MOBILE_NCNN_MODELS.values())
    config = next((entry for entry in all_models if entry[0] == model_name), None)
    if config is None:
        fail("model_not_found", 404)
    _, env_name, default_hash = config
    path, expected_hash = mobile_model_config(env_name, default_hash)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, expected_hash):
        logger.error("mobile_model_hash_mismatch model=%s", model_name)
        fail("model_integrity_failed", 503)
    return FileResponse(path, media_type="application/octet-stream", headers={
        "Cache-Control": "private, no-store, no-cache, max-age=0",
        "X-Content-Type-Options": "nosniff",
        "Cross-Origin-Resource-Policy": "same-origin",
        "ETag": f'"{digest}"',
    })


@app.post("/api/admin/mobile-inference/diagnostics", status_code=202)
async def mobile_inference_diagnostics(request: Request, x_csrf_token: str = Header(default="")):
    require_tools(request, x_csrf_token)
    diagnostic_id = uuid.uuid4()
    diagnostic_dir = None
    try:
        form = await request.form(max_files=8, max_fields=4, max_part_size=12 * 1024 * 1024)
        raw_payload = form.get("payload", "{}")
        if not isinstance(raw_payload, str) or len(raw_payload) > 256_000:
            fail("diagnostic_payload_too_large", 413)
        payload = json.loads(raw_payload)
        if not isinstance(payload, dict):
            fail("diagnostic_payload_invalid", 400)
        if payload.get("schema") == "trial-1" and (len(raw_payload.encode()) >= 32768 or len(form.multi_items()) != 1):
            fail("invalid_batch", 400)
        diagnostic_id = uuid.UUID(str(payload.get("diagnostic_id", diagnostic_id)))
        with connection() as db:
            exists = db.execute("SELECT 1 FROM mobile_inference_diagnostics WHERE id=%s", (diagnostic_id,)).fetchone()
        if exists:
            fail("diagnostic_id_conflict", 409)
        if any(isinstance(item, UploadFile) for _, item in form.multi_items()):
            directory = STORE / "mobile-inference-diagnostics" / str(diagnostic_id)
            try:
                directory.mkdir(mode=0o700, parents=True)
            except FileExistsError:
                fail("diagnostic_id_conflict", 409)
            diagnostic_dir = directory
        artifacts = {}
        total = 0
        for key, item in form.multi_items():
            if key == "payload" or not isinstance(item, UploadFile):
                continue
            safe_name = {
                "frame": "frame.jpg", "model_input": "model-input.jpg", "water_mask": "water-mask-448.png",
                "selector_mask": "selector-mask-224.png", "selected_region": "selected-source-region.jpg",
            }.get(key)
            if safe_name is None:
                continue
            data = await item.read(12 * 1024 * 1024 + 1)
            total += len(data)
            if len(data) > 12 * 1024 * 1024 or total > 24 * 1024 * 1024:
                fail("diagnostic_artifact_too_large", 413)
            target = diagnostic_dir / safe_name
            target.write_bytes(data)
            os.chmod(target, 0o600)
            artifacts[key] = {"path": str(target), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        await form.close()
        user_agent = request.headers.get("user-agent", "")[:512]
        with connection() as db:
            db.execute(
                "INSERT INTO mobile_inference_diagnostics(id,user_agent,payload,artifacts) VALUES (%s,%s,%s,%s)",
                (diagnostic_id, user_agent, Jsonb(payload), Jsonb(artifacts)),
            )
        logger.info("mobile_inference_diagnostic id=%s state=%s stages=%s artifacts=%s", diagnostic_id,
                    str(payload.get("state", "unknown"))[:64], len(payload.get("events", [])) if isinstance(payload.get("events"), list) else 0,
                    ",".join(sorted(artifacts)))
        return JSONResponse({"diagnostic_id": str(diagnostic_id), "stored_artifacts": sorted(artifacts)}, status_code=202,
                            headers={"Cache-Control": "private, no-store"})
    except HTTPException:
        if diagnostic_dir is not None and diagnostic_dir.exists():
            shutil.rmtree(diagnostic_dir, ignore_errors=True)
        raise
    except Exception as error:
        if diagnostic_dir is not None and diagnostic_dir.exists():
            shutil.rmtree(diagnostic_dir, ignore_errors=True)
        logger.exception("mobile_inference_diagnostic_store_failed id=%s error_type=%s", diagnostic_id, type(error).__name__)
        raise HTTPException(500, detail={"code": "diagnostic_store_failed", "diagnostic_id": str(diagnostic_id)})


@app.get("/api/admin/mobile-inference/progress/{session_id}")
def mobile_inference_progress(session_id: uuid.UUID, request: Request):
    require_tools(request)
    with connection() as db:
        rows = db.execute(
            """SELECT payload FROM mobile_inference_diagnostics
               WHERE payload->>'schema' = 'trial-1' AND payload->>'session_id' = %s
               ORDER BY (payload->>'batch')::int""", (str(session_id),)
        ).fetchall()
    if not rows:
        fail("diagnostic_not_found", 404)
    outcomes = {}
    step = event = batch = lost = 0
    receipt = False
    for row in rows:
        payload = row["payload"]
        batch = max(batch, payload["batch"])
        lost = max(lost, payload.get("lost", 0))
        for item in payload["events"]:
            event = max(event, item["seq"])
            if item.get("mode") != "guided" and item["name"] != "skipped":
                continue
            index = item["step"]
            if item["name"] == "block_start":
                step = index
            elif item["name"] == "block_end":
                outcome = item["data"]["outcome"]
                outcomes[index] = outcome
                step = index + 1 if outcome == "completed" else index
                if index in (1, 37) and outcome == "completed":
                    receipt = True
            elif item["name"] == "skipped":
                outcomes[index] = "skipped"
                step = index + 1
    return JSONResponse({
        "id": str(session_id), "version": 2, "event": event, "batch": batch,
        "ack": batch, "lost": lost, "step": step, "outcomes": outcomes, "receipt": receipt,
    }, headers={"Cache-Control": "private, no-store"})


@app.get("/api/admin/mobile-inference/diagnostics/{diagnostic_id}")
def get_mobile_inference_diagnostic(diagnostic_id: uuid.UUID, request: Request):
    require_tools(request)
    with connection() as db:
        row = db.execute("SELECT id,created_at,user_agent,payload,artifacts FROM mobile_inference_diagnostics WHERE id=%s", (diagnostic_id,)).fetchone()
    if not row:
        fail("diagnostic_not_found", 404)
    row["id"] = str(row["id"])
    row["created_at"] = iso(row["created_at"])
    return JSONResponse(row, headers={"Cache-Control": "private, no-store"})


@app.post("/api/admin/logout")
def logout(request: Request, response: Response, x_csrf_token: str = Header(default="")):
    session(request, x_csrf_token)
    digest = hashlib.sha256(request.cookies["swimmable_session"].encode()).hexdigest()
    with connection() as db:
        db.execute("DELETE FROM sessions WHERE token_hash=%s", (digest,))
    response.delete_cookie("swimmable_session", path="/api/admin")
    response.delete_cookie("signed_in", path="/")
    response.delete_cookie("swimmable_session", path="/assets")
    response.delete_cookie("swimmable_session", path="/")
    return {"status": "ok"}


@app.post("/api/admin/photos", status_code=202)
async def upload(request: Request, x_csrf_token: str = Header(default="")):
    session(request, x_csrf_token)
    diagnostic_id = uuid.uuid4()
    if int(request.headers.get("content-length", "0")) > MAX_UPLOAD + 1_000_000:
        logger.warning("photo_upload_rejected diagnostic_id=%s reason=image_too_large content_length=%s", diagnostic_id, request.headers.get("content-length"))
        raise HTTPException(413, detail={"code": "image_too_large", "diagnostic_id": str(diagnostic_id)})
    form = await request.form(max_files=1, max_fields=0, max_part_size=MAX_UPLOAD + 1)
    image = form.get("image")
    if not isinstance(image, UploadFile):
        logger.warning("photo_upload_rejected diagnostic_id=%s reason=image_file_missing", diagnostic_id)
        raise HTTPException(400, detail={"code": "image_invalid", "diagnostic_id": str(diagnostic_id)})
    data = await image.read(MAX_UPLOAD + 1)
    await form.close()
    if len(data) > MAX_UPLOAD:
        logger.warning("photo_upload_rejected diagnostic_id=%s reason=image_too_large bytes=%s", diagnostic_id, len(data))
        raise HTTPException(413, detail={"code": "image_too_large", "diagnostic_id": str(diagnostic_id)})
    declared_type = (image.content_type or "unknown").lower().split(";", 1)[0]
    if not declared_type or any(not (char.isalnum() or char in "/.+-_" ) for char in declared_type):
        declared_type = "invalid"
    source_extension = Path(image.filename or "").suffix.lower()
    if len(source_extension) > 12 or any(not (char.isalnum() or char == ".") for char in source_extension):
        source_extension = ".unknown"
    captured = datetime.now(TZ).astimezone(timezone.utc)
    assumed = False
    capture_assumed = True
    width = height = 0
    image_format = "UNDECODED"
    header_readable = False
    try:
        with Image.open(io.BytesIO(data)) as decoded:
            image_format = decoded.format or "UNKNOWN"
            captured, assumed, capture_assumed = capture_time(decoded)
            width, height = decoded.width, decoded.height
            image_format = decoded.format or "UNKNOWN"
            if width * height > 50_000_000:
                logger.warning("photo_upload_rejected diagnostic_id=%s reason=image_dimensions_invalid format=%s width=%s height=%s bytes=%s", diagnostic_id, image_format, width, height, len(data))
                raise HTTPException(400, detail={"code": "image_dimensions_invalid", "diagnostic_id": str(diagnostic_id)})
            header_readable = True
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        logger.warning("photo_upload_header_failed diagnostic_id=%s declared_type=%s extension=%s bytes=%s error_type=%s", diagnostic_id, declared_type, source_extension, len(data), type(error).__name__)
    extension = {"HEIF": ".heic", "AVIF": ".avif", "JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "TIFF": ".tiff", "BMP": ".bmp", "GIF": ".gif", "JPEG2000": ".jp2"}.get(image_format, ".img")
    logger.info("photo_upload_diagnostic diagnostic_id=%s header=%s format=%s declared_type=%s extension=%s bytes=%s width=%s height=%s capture_time_assumed=%s offset_assumed=%s", diagnostic_id, "ok" if header_readable else "failed", image_format, declared_type, source_extension, len(data), width, height, capture_assumed, assumed)
    digest = hashlib.sha256(data).hexdigest()
    photo_id, job_id = diagnostic_id, uuid.uuid4()
    path = STORE / "originals" / f"{photo_id}{extension}"
    with connection() as db:
        existing = db.execute("SELECT j.id,j.state,p.captured_at FROM photos p JOIN prediction_jobs j ON j.photo_id=p.id WHERE p.sha256=%s", (digest,)).fetchone()
        if existing:
            return {"job_id": str(existing["id"]), "state": existing["state"], "duplicate": True, "captured_at": iso(existing["captured_at"]), "diagnostic_id": str(diagnostic_id)}
        path.write_bytes(data)
        try:
            inserted = db.execute("""INSERT INTO photos(id,sha256,private_path,original_name,captured_at,offset_assumed,capture_time_assumed,width,height,format)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(sha256) DO NOTHING RETURNING id""", (photo_id, digest, str(path), Path(image.filename or "photo").name[:255], captured, assumed, capture_assumed, width, height, image_format)).fetchone()
            if not inserted:
                path.unlink(missing_ok=True)
                existing = db.execute("SELECT j.id,j.state,p.captured_at FROM photos p JOIN prediction_jobs j ON j.photo_id=p.id WHERE p.sha256=%s", (digest,)).fetchone()
                if not existing:
                    raise HTTPException(409, detail={"code": "upload_conflict", "diagnostic_id": str(diagnostic_id)})
                return {"job_id": str(existing["id"]), "state": existing["state"], "duplicate": True, "captured_at": iso(existing["captured_at"]), "diagnostic_id": str(diagnostic_id)}
            db.execute("INSERT INTO prediction_jobs(id,photo_id) VALUES (%s,%s)", (job_id, photo_id))
        except Exception:
            path.unlink(missing_ok=True)
            raise
    return {"job_id": str(job_id), "state": "queued", "duplicate": False, "captured_at": iso(captured), "offset_assumed": assumed, "capture_time_assumed": capture_assumed, "diagnostic_id": str(diagnostic_id)}


@app.get("/api/admin/photo-average")
def photo_average(request: Request):
    session(request)
    with connection() as db:
        group = recent_prediction_group(db)
        if not group:
            return {"photo_count": 0, "waviness": None, "score": None, "captured_at": None}
        latest = max(group, key=lambda item: item["captured_at"])
        obs = {kind: db.execute("SELECT * FROM source_observations WHERE source=%s ORDER BY measured_at DESC,id DESC LIMIT 1", (kind,)).fetchone() for kind in ("air", "sea")}
        highest_waviness = highest_waviness_prediction(group)
        selected_score = None
        if all(obs.values()):
            for item in group:
                item_score = score(item['waviness'], obs['sea']['temperature_c'], obs['air']['temperature_c'])
                db.execute("""INSERT INTO score_revisions(policy_version,air_observation_id,sea_observation_id,prediction_id,score,policy_snapshot)
                    VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""", (POLICY.version, obs['air']['id'], obs['sea']['id'], item['id'], item_score, Jsonb(asdict(POLICY))))
                if item['id'] == highest_waviness['id']:
                    selected_score = item_score
        return {"photo_count": len(group), "waviness": highest_waviness['waviness'],
                "score": selected_score, "captured_at": iso(latest['captured_at'])}


@app.get("/api/admin/jobs/{job_id}")
def job(request: Request, job_id: uuid.UUID):
    session(request)
    with connection() as db:
        row = db.execute("""SELECT j.id,j.photo_id AS diagnostic_id,j.state,j.queued_at,j.started_at,j.finished_at,j.error_code, ph.original_name, ph.captured_at,
            p.waviness,p.model_version,p.preprocessing_version,p.preprocessing_seconds,p.prediction_seconds,
            EXTRACT(EPOCH FROM (j.started_at-j.queued_at)) AS queue_seconds,
            EXTRACT(EPOCH FROM (j.finished_at-j.started_at)) AS processing_seconds,
            (SELECT score FROM score_revisions WHERE prediction_id=p.id ORDER BY created_at DESC,id DESC LIMIT 1) AS score
            FROM prediction_jobs j JOIN photos ph ON ph.id=j.photo_id LEFT JOIN predictions p ON p.photo_id=j.photo_id WHERE j.id=%s""", (job_id,)).fetchone()
    if not row:
        fail("job_not_found", 404)
    return {key: iso(value) if isinstance(value, datetime) else str(value) if isinstance(value, uuid.UUID) else float(value) if key in ('queue_seconds', 'processing_seconds') and value is not None else value for key, value in row.items()}
