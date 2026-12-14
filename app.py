"""Backend FastAPI cho web chuyển hội thoại tiếng Pháp thành audio biểu cảm."""

from __future__ import annotations

import os
import re
import secrets
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audio_engine import (
    DEFAULT_TTS_MODEL,
    VOICE_CATALOG,
    LevelType,
    ToneType,
    generate_french_audio,
    wav_to_mp3,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
load_dotenv(BASE_DIR / ".env")

MAX_CACHED_AUDIOS = 15
ALLOWED_TTS_MODELS = ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts")


@dataclass
class CachedAudio:
    audio_bytes: bytes
    media_type: str
    filename: str
    created_at: str


_audio_cache: OrderedDict[str, CachedAudio] = OrderedDict()
_cache_lock = threading.Lock()


def _store_audio(mp3_bytes: bytes, level: str, delf_mode: bool) -> tuple[str, str]:
    audio_id = uuid.uuid4().hex[:12]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_delf2x" if delf_mode else ""
    filename = f"tieng_phap_{level.lower()}{suffix}_{timestamp}.mp3"

    with _cache_lock:
        _audio_cache[audio_id] = CachedAudio(
            audio_bytes=mp3_bytes,
            media_type="audio/mpeg",
            filename=filename,
            created_at=timestamp,
        )
        _audio_cache.move_to_end(audio_id)
        while len(_audio_cache) > MAX_CACHED_AUDIOS:
            _audio_cache.popitem(last=False)

    return audio_id, filename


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
            "message": "Backend Studio Audio Tiếng Pháp đang chạy. Giao diện sẽ có ở Bước 3.",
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
                status_code=502,
                detail="GEMINI_API_KEY trên máy chủ không hợp lệ hoặc không có quyền truy cập model.",
            ) from exc
        raise HTTPException(
            status_code=500,
            detail=f"Không thể tạo audio lúc này: {err_msg}",
        ) from exc

    mp3_bytes = wav_to_mp3(result.wav_bytes)
    audio_id, filename = _store_audio(mp3_bytes, payload.level, result.delf_mode)

    return {
        "audio_id": audio_id,
        "filename": filename,
        "audio_url": f"/api/audio/{audio_id}",
        "download_url": f"/api/audio/{audio_id}?download=1",
        "duration_sec": round(result.duration_sec, 1),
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

    data = cached.audio_bytes
    total_size = len(data)
    disposition = "attachment" if download else "inline"
    base_headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f'{disposition}; filename="{cached.filename}"',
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
                media_type=cached.media_type,
                headers=headers,
            )

    headers = {**base_headers, "Content-Length": str(total_size)}
    return Response(content=data, media_type=cached.media_type, headers=headers)
