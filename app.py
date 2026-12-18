"""Backend FastAPI cho web chuyển hội thoại tiếng Pháp thành audio biểu cảm."""

from __future__ import annotations

import os
import re
import secrets
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audio_engine import (
    DEFAULT_SPEED,
    DEFAULT_TTS_MODEL,
    MAX_SPEED,
    MIN_SPEED,
    VOICE_CATALOG,
    LevelType,
    ToneType,
    assemble_pcm_with_mode,
    encode_pcm_output,
    generate_french_audio,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
load_dotenv(BASE_DIR / ".env")

MAX_CACHED_AUDIOS = 8
ALLOWED_TTS_MODELS = ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts")


@dataclass
class RenderedVariant:
    audio_bytes: bytes
    media_type: str
    filename: str
    duration_sec: float


@dataclass
class CachedAudio:
    dialogue_pcm: bytes
    audio_info: tuple[int, int, int]
    level: str
    delf_mode: bool
    delf_pause_sec: float
    default_speed: float
    created_at: str
    variants: dict[str, RenderedVariant] = field(default_factory=dict)


_audio_cache: OrderedDict[str, CachedAudio] = OrderedDict()
_cache_lock = threading.Lock()


def _speed_key(speed: float) -> str:
    clamped = max(MIN_SPEED, min(MAX_SPEED, round(float(speed), 2)))
    return f"{clamped:.2f}"


def _build_filename(level: str, delf_mode: bool, speed: float, timestamp: str, ext: str) -> str:
    suffix = "_delf2x" if delf_mode else ""
    speed_tag = f"_{speed:.2f}x".replace(".00x", "x").replace("0x", "x")
    return f"tieng_phap_{level.lower()}{speed_tag}{suffix}_{timestamp}.{ext}"


def _render_variant(item: CachedAudio, speed: float) -> RenderedVariant:
    key = _speed_key(speed)
    with _cache_lock:
        existing = item.variants.get(key)
        if existing is not None:
            return existing

    clamped_speed = float(key)
    final_pcm, duration_sec = assemble_pcm_with_mode(
        dialogue_pcm=item.dialogue_pcm,
        audio_info=item.audio_info,
        speed=clamped_speed,
        delf_mode=item.delf_mode,
        delf_pause_sec=item.delf_pause_sec,
    )
    audio_bytes, media_type, ext = encode_pcm_output(final_pcm, item.audio_info)
    filename = _build_filename(item.level, item.delf_mode, clamped_speed, item.created_at, ext)
    variant = RenderedVariant(
        audio_bytes=audio_bytes,
        media_type=media_type,
        filename=filename,
        duration_sec=round(duration_sec, 1),
    )

    with _cache_lock:
        # Giữ tối đa 4 tốc độ trong mỗi audio để tiết kiệm RAM trên Render gói miễn phí
        if len(item.variants) >= 4:
            item.variants.pop(next(iter(item.variants)))
        item.variants[key] = variant

    return variant


def _store_audio(
    dialogue_pcm: bytes,
    audio_info: tuple[int, int, int],
    level: str,
    delf_mode: bool,
    delf_pause_sec: float,
    speed: float,
) -> tuple[str, RenderedVariant]:
    audio_id = uuid.uuid4().hex[:12]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    item = CachedAudio(
        dialogue_pcm=dialogue_pcm,
        audio_info=audio_info,
        level=level,
        delf_mode=delf_mode,
        delf_pause_sec=delf_pause_sec,
        default_speed=speed,
        created_at=timestamp,
    )
    variant = _render_variant(item, speed)

    with _cache_lock:
        _audio_cache[audio_id] = item
        _audio_cache.move_to_end(audio_id)
        while len(_audio_cache) > MAX_CACHED_AUDIOS:
            _audio_cache.popitem(last=False)

    return audio_id, variant


def _get_audio(audio_id: str) -> CachedAudio | None:
    with _cache_lock:
        item = _audio_cache.get(audio_id)
        if item is not None:
            _audio_cache.move_to_end(audio_id)
        return item


def _get_expected_passcode() -> str:
    return os.getenv("APP_PASSCODE", "").strip()


def _verify_passcode(provided: str | None) -> None:
    expected = _get_expected_passcode()
    if not expected:
        return
    if not provided or not secrets.compare_digest(provided.strip(), expected):
        raise HTTPException(
            status_code=401,
            detail="Mã truy cập không đúng. Vui lòng nhập lại mã PIN.",
        )


class GenerateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    level: LevelType = "A1"
    tone: ToneType = "expressive"
    speed: float = Field(default=DEFAULT_SPEED, ge=MIN_SPEED, le=MAX_SPEED)
    include_title: bool = False
    delf_mode: bool = False
    delf_pause_sec: float = Field(default=6.0, ge=2.0, le=30.0)
    tts_model: Literal["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"] = DEFAULT_TTS_MODEL
    voice_overrides: dict[str, str] = Field(default_factory=dict)


app = FastAPI(
    title="Studio Audio Tiếng Pháp",
    description="Chuyển văn bản/hội thoại tiếng Pháp thành audio biểu cảm chuẩn A1/A2/B1 & DELF.",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> Response:
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse(
        {
            "message": "Backend Studio Audio Tiếng Pháp đang chạy.",
            "health": "/api/health",
            "config": "/api/config",
        }
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> dict[str, object]:
    voices = [
        {
            "name": name,
            "gender": info["gender"],
            "age": info["age"],
            "trait": info["trait"],
        }
        for name, info in VOICE_CATALOG.items()
    ]
    return {
        "passcode_required": bool(_get_expected_passcode()),
        "has_api_key": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "levels": ["A1", "A2", "B1"],
        "tones": ["expressive", "calm"],
        "default_speed": DEFAULT_SPEED,
        "tts_models": list(ALLOWED_TTS_MODELS),
        "default_tts_model": DEFAULT_TTS_MODEL,
        "voices": voices,
    }


@app.post("/api/verify-passcode")
def verify_passcode_endpoint(
    x_app_passcode: str | None = Header(default=None),
) -> dict[str, bool]:
    _verify_passcode(x_app_passcode)
    return {"ok": True}


@app.post("/api/generate")
def generate_audio_endpoint(
    payload: GenerateRequest,
    x_app_passcode: str | None = Header(default=None),
) -> dict[str, object]:
    _verify_passcode(x_app_passcode)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "DAN_API_KEY_CUA_BAN_VAO_DAY":
        raise HTTPException(
            status_code=500,
            detail="Máy chủ chưa được cấu hình GEMINI_API_KEY.",
        )

    cleaned_text = payload.text.strip()
    if not cleaned_text:
        raise HTTPException(
            status_code=400,
            detail="Vui lòng dán đoạn hội thoại hoặc văn bản tiếng Pháp trước khi tạo.",
        )

    try:
        result = generate_french_audio(
            raw_text=cleaned_text,
            api_key=api_key,
            level=payload.level,
            tone=payload.tone,
            include_title=payload.include_title,
            delf_mode=payload.delf_mode,
            delf_pause_sec=payload.delf_pause_sec,
            speed=payload.speed,
            voice_overrides=payload.voice_overrides or None,
            tts_model=payload.tts_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        err_msg = str(exc)
        lower = err_msg.lower()
        if "429" in err_msg or "quota" in lower or "rate" in lower or "resource_exhausted" in lower:
            if payload.tts_model == "gemini-3.8-flash-tts":
                msg = (
                    "Pro Mode đang tạm hết hạn mức miễn phí (quota). "
                    "Bạn có thể bấm nút bên dưới để chuyển nhanh sang Normal Mode và tạo tiếp ngay!"
                )
            else:
                msg = (
                    "API key miễn phí đang chạm giới hạn tạm thời. "
                    "Hãy chờ khoảng 1 phút rồi thử lại nhé."
                )
            raise HTTPException(status_code=429, detail=msg) from exc
        if "401" in err_msg or "403" in err_msg or "api key" in lower or "permission" in lower:
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY trên máy chủ không hợp lệ hoặc không có quyền truy cập model.",
            ) from exc
        raise HTTPException(
            status_code=500,
            detail=f"Không thể tạo audio lúc này: {err_msg}",
        ) from exc

    audio_id, variant = _store_audio(
        dialogue_pcm=result.dialogue_pcm,
        audio_info=result.audio_info,
        level=payload.level,
        delf_mode=result.delf_mode,
        delf_pause_sec=payload.delf_pause_sec,
        speed=result.speed,
    )
    speed_param = _speed_key(result.speed)

    return {
        "audio_id": audio_id,
        "filename": variant.filename,
        "audio_url": f"/api/audio/{audio_id}?speed={speed_param}",
        "download_url": f"/api/audio/{audio_id}?speed={speed_param}&download=1",
        "duration_sec": variant.duration_sec,
        "speed": result.speed,
        "tts_api_calls": result.tts_api_calls,
        "delf_mode": result.delf_mode,
        "scene_summary": result.script.scene_summary,
        "speakers": [sp.model_dump() for sp in result.script.speakers],
        "turns": [turn.model_dump() for turn in result.script.turns],
    }


@app.get("/api/audio/{audio_id}")
def get_audio_endpoint(
    audio_id: str,
    request: Request,
    speed: float | None = Query(default=None, ge=MIN_SPEED, le=MAX_SPEED),
    download: bool = Query(default=False),
) -> Response:
    if not re.fullmatch(r"[a-f0-9]{12}", audio_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy file audio.")

    cached = _get_audio(audio_id)
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail="File audio đã hết hạn trong bộ nhớ tạm. Vui lòng bấm Tạo lại.",
        )

    target_speed = cached.default_speed if speed is None else speed
    variant = _render_variant(cached, target_speed)

    data = variant.audio_bytes
    total_size = len(data)
    disposition = "attachment" if download else "inline"
    base_headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f'{disposition}; filename="{variant.filename}"',
        "Cache-Control": "private, max-age=600",
    }

    range_header = request.headers.get("range")
    if range_header and not download:
        match = re.match(r"bytes=(\d+)-(\d*)", range_header.strip())
        if match:
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else total_size - 1
            if start >= total_size or start > end:
                return Response(
                    status_code=416,
                    headers={"Content-Range": f"bytes */{total_size}"},
                )
            end = min(end, total_size - 1)
            chunk = data[start : end + 1]
            headers = {
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{total_size}",
                "Content-Length": str(len(chunk)),
            }
            return Response(
                content=chunk,
                status_code=206,
                media_type=variant.media_type,
                headers=headers,
            )

    headers = {**base_headers, "Content-Length": str(total_size)}
    return Response(content=data, media_type=variant.media_type, headers=headers)
