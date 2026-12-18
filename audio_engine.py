"""Lõi xử lý tự động chuyển hội thoại/văn bản tiếng Pháp thành audio biểu cảm.

Gồm 2 giai đoạn:
1. AI Director (gemini-4-hydrogen): tự phân vai, chọn giọng, viết chỉ dẫn diễn xuất
   (lên giọng câu hỏi, cảm xúc tự nhiên, tốc độ theo trình độ A1/A2/B1) và điểm ngắt.
2. TTS Engine (gemini-3.8-flash-tts): gom nhóm tối ưu tối đa 2 người/lượt gọi API,
   ghép WAV mượt mà và hỗ trợ chế độ nghe 2 lần kèm tiếng bíp chuẩn DELF.
"""

from __future__ import annotations

import base64
import io
import math
import os
import struct
import wave
from dataclasses import dataclass
from typing import Any, Literal

from google import genai
from google.genai import interactions, types
import numpy as np
from pydantic import BaseModel, Field

try:
    import lameenc  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    lameenc = None

DIRECTOR_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-lite-tts"
DEFAULT_SPEED = 0.85
MIN_SPEED = 0.70
MAX_SPEED = 1.25

LevelType = Literal["A1", "A2", "B1"]
ToneType = Literal["expressive", "calm"]

# Danh sách giọng Gemini 3.8 đã kiểm chứng, phân loại rõ để AI Director chọn chuẩn
VOICE_CATALOG: dict[str, dict[str, str]] = {
    # Giọng nam trẻ / năng động
    "Puck": {"gender": "male", "age": "young", "trait": "upbeat, playful, lively"},
    "Fenrir": {"gender": "male", "age": "young", "trait": "excitable, energetic"},
    "Sadachbia": {"gender": "male", "age": "young", "trait": "lively, bright"},
    # Giọng nam trưởng thành / ấm áp
    "Charon": {"gender": "male", "age": "adult", "trait": "informative, clear"},
    "Achird": {"gender": "male", "age": "adult", "trait": "friendly, warm"},
    "Orus": {"gender": "male", "age": "adult", "trait": "firm, clear"},
    # Giọng nữ trẻ / tươi sáng
    "Leda": {"gender": "female", "age": "young", "trait": "youthful, bright, cheerful"},
    "Zephyr": {"gender": "female", "age": "young", "trait": "bright, expressive"},
    "Laomedeia": {"gender": "female", "age": "young", "trait": "upbeat, lively"},
    "Aoede": {"gender": "female", "age": "young", "trait": "breezy, natural"},
    # Giọng nữ trưởng thành / cô giáo / phát thanh
    "Sulafat": {"gender": "female", "age": "adult", "trait": "warm, engaging teacher"},
    "Vindemiatrix": {"gender": "female", "age": "adult", "trait": "gentle, calm"},
    "Kore": {"gender": "female", "age": "adult", "trait": "firm, crisp articulation"},
    "Erinome": {"gender": "female", "age": "adult", "trait": "clear, studio narrator"},
}

ALLOWED_VOICES = set(VOICE_CATALOG.keys())


class SpeakerProfile(BaseModel):
    name: str = Field(description="Tên nhân vật chuẩn hóa (ví dụ: Amine, Kenza, La maîtresse).")
    role_summary: str = Field(
        description="Mô tả ngắn vai trò/giới tính/độ tuổi bằng tiếng Việt (vd: Học sinh nam, Cô giáo nữ)."
    )
    voice: str = Field(
        description=(
            "Tên giọng chọn từ danh sách cho phép: "
            "Puck, Fenrir, Sadachbia, Charon, Achird, Orus, "
            "Leda, Zephyr, Laomedeia, Aoede, Sulafat, Vindemiatrix, Kore, Erinome."
        )
    )


class DialogueTurn(BaseModel):
    speaker: str = Field(description="Tên nhân vật khớp với trường name trong danh sách speakers.")
    text: str = Field(
        description=(
            "Lời thoại tiếng Pháp giữ nguyên 100% từ gốc. Có thể viết HOA 1-2 từ khóa cần nhấn mạnh "
            "tự nhiên (như TRÈS, TOUTES) và chèn tối đa 1 thẻ <short pause> ở chỗ ngắt hợp lý."
        )
    )
    style: str = Field(
        description=(
            "Chỉ dẫn diễn xuất ngắn gọn bằng tiếng Anh cho speech_metadata.style: "
            "nêu rõ cảm xúc, ngữ điệu (như rising pitch at the end of the question), và nhịp độ."
        )
    )
    pause_after_sec: float = Field(
        default=0.6,
        description="Khoảng nghỉ (giây) sau khi kết thúc cụm/lượt này nếu đổi nhóm người nói (0.4 đến 1.2).",
    )


class DirectedScript(BaseModel):
    scene_summary: str = Field(description="Tóm tắt ngắn bối cảnh hội thoại bằng tiếng Việt.")
    speakers: list[SpeakerProfile] = Field(description="Danh sách các nhân vật trong đoạn audio.")
    turns: list[DialogueTurn] = Field(description="Thứ tự từng lượt thoại đã được đạo diễn.")


@dataclass
class SynthesisResult:
    wav_bytes: bytes
    dialogue_pcm: bytes
    audio_info: tuple[int, int, int]
    duration_sec: float
    script: DirectedScript
    tts_api_calls: int
    delf_mode: bool
    speed: float


def _build_director_prompt(
    raw_text: str,
    level: LevelType,
    tone: ToneType,
    include_title: bool,
) -> str:
    level_guidance = {
        "A1": (
            "Target CEFR A1 beginner French learners: clear, slightly slow and easy-to-follow "
            "pace, crisp articulation and clear French liaison, YET still lively and natural "
            "(NEVER dry, flat, or robotic)."
        ),
        "A2": (
            "Target CEFR A2 elementary French learners: gentle natural pace, clear articulation "
            "and expressive everyday melody."
        ),
        "B1": (
            "Target CEFR B1 intermediate French learners: natural everyday French conversational "
            "pace with authentic expressive prosody."
        ),
    }[level]

    tone_guidance = (
        "Expressive, animated, human-like acting: clear rising pitch at the end of French "
        "questions (?), enthusiastic/warm melody on exclamations and compliments, upbeat "
        "natural listing intonation, and engaging energy for teachers/adults."
        if tone == "expressive"
        else "Warm, gentle, calm and clear textbook delivery while keeping natural French "
        "question rising intonation and human warmth."
    )

    title_rule = (
        "If the input begins with an exercise header/title (e.g. 'Ex4. Écoute et complète...'), "
        "KEEP it as the first turn spoken by a warm narrator/teacher voice (e.g. 'Narratrice' "
        "using 'Sulafat' or 'Erinome'), expanding abbreviations like 'Ex4.' to 'Exercice quatre.'."
        if include_title
        else "If the input contains an exercise header/title line (e.g. 'Ex4. Écoute et complète ce dialogue'), "
        "EXCLUDE/SKIP that header line completely so the audio starts directly with the spoken content."
    )

    voices_desc = "\n".join(
        f"- {name}: {info['gender']}, {info['age']} ({info['trait']})"
        for name, info in VOICE_CATALOG.items()
    )

    return f"""You are an expert French FLE (Français Langue Étrangère) audio director preparing a script for Gemini 3.8 Flash TTS.

Analyze the user's raw French text (it may be a multi-speaker dialogue or a single-speaker passage) and produce a DirectedScript JSON.

STRICT RULES:
1. VERBATIM FRENCH: Preserve every spoken French word faithfully. Do NOT translate, add, or remove dialogue words. Fix only obvious stray spacing or add missing end punctuation ('!' on clear compliments/calls if helpful for lively intonation).
2. TITLE HANDLING: {title_rule}
3. VOICE CASTING: Assign each distinct speaker a distinct, fitting voice from ONLY this list:
{voices_desc}
   - Young boys / male students -> prefer Puck, Fenrir, Sadachbia.
   - Young girls / female students -> prefer Leda, Zephyr, Laomedeia, Aoede.
   - Female teachers / adult women -> prefer Sulafat, Vindemiatrix, Kore, Erinome.
   - Adult men -> prefer Charon, Achird, Orus.
   - If the text has no speaker labels (monologue/reading), use one speaker named "Narratrice" (Sulafat) or "Narrateur" (Achird).
4. EXPRESSIVE ACTING (CRITICAL — follow Gemini 3.8 TTS best practices):
   - {level_guidance}
   - {tone_guidance}
   - Keep each turn's `style` field vivid, focused, and concrete about pitch/melody/emotion (around 12-25 English words). Avoid dry words like "monotone", "textbook narrator", or "measured" repeated blindly; instead describe real human delivery (e.g., "playful, genuinely curious and expressive, lively melody with a clear rising pitch at the end of the question, speaking slightly slowly and clearly").
   - For questions ending with '?', ALWAYS explicitly mention rising questioning pitch/inflection in `style`.
   - For calls to attention (e.g. "Les enfants"), use bright lively energy with '!' and a single `<short pause>` after it.
   - Use ALL-CAPS sparingly on 1-2 genuinely stressed words where emphasis makes the French sound alive (e.g. "TOUTES", "TRÈS"), and NEVER capitalize whole sentences.
   - Use `<short pause>` sparingly (0 or 1 per turn, e.g., after an intro phrase or before a list) — do NOT chop short lists into robotic fragments.
   - Never put stage directions inside `text` — only spoken French plus optional `<short pause>` or `<breath>`.

RAW FRENCH INPUT:
\"\"\"
{raw_text.strip()}
\"\"\"
"""


def direct_script(
    client: genai.Client,
    raw_text: str,
    level: LevelType = "A1",
    tone: ToneType = "expressive",
    include_title: bool = False,
    voice_overrides: dict[str, str] | None = None,
    director_model: str = DIRECTOR_MODEL,
) -> DirectedScript:
    """Dùng Gemini phân tích hội thoại thô và tạo kịch bản diễn xuất chuẩn."""
    if not raw_text.strip():
        raise ValueError("Nội dung văn bản không được để trống.")

    prompt = _build_director_prompt(raw_text, level, tone, include_title)
    response = client.interactions.create(
        model=director_model,
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": DirectedScript.model_json_schema(),
        },
        store=False,
    )
    if not isinstance(response, interactions.Interaction) or not response.output_text:
        raise RuntimeError("Không nhận được kịch bản từ AI Director.")

    script = DirectedScript.model_validate_json(response.output_text)
    if not script.turns:
        raise RuntimeError("Không tìm thấy câu thoại nào để đọc.")

    # Đảm bảo mọi speaker đều có voice hợp lệ và áp dụng voice_overrides nếu có
    overrides = voice_overrides or {}
    fallback_voices = ["Puck", "Leda", "Sulafat", "Achird", "Zephyr", "Charon"]
    speaker_map: dict[str, SpeakerProfile] = {}

    for idx, sp in enumerate(script.speakers):
        chosen = overrides.get(sp.name, sp.voice)
        if chosen not in ALLOWED_VOICES:
            chosen = fallback_voices[idx % len(fallback_voices)]
        sp.voice = chosen
        speaker_map[sp.name] = sp

    for turn in script.turns:
        if turn.speaker not in speaker_map:
            fallback = fallback_voices[len(speaker_map) % len(fallback_voices)]
            profile = SpeakerProfile(
                name=turn.speaker,
                role_summary="Nhân vật",
                voice=overrides.get(turn.speaker, fallback)
                if overrides.get(turn.speaker) in ALLOWED_VOICES
                else fallback,
            )
            script.speakers.append(profile)
            speaker_map[turn.speaker] = profile

    return script


def group_turns_for_tts(script: DirectedScript) -> list[list[DialogueTurn]]:
    """Gom liên tiếp các lượt thoại vào từng nhóm tối đa 2 nhân vật để tối ưu multi-speaker TTS."""
    groups: list[list[DialogueTurn]] = []
    current_group: list[DialogueTurn] = []
    current_speakers: set[str] = set()

    for turn in script.turns:
        if turn.speaker in current_speakers or len(current_speakers) < 2:
            current_group.append(turn)
            current_speakers.add(turn.speaker)
        else:
            groups.append(current_group)
            current_group = [turn]
            current_speakers = {turn.speaker}

    if current_group:
        groups.append(current_group)
    return groups


def _extract_wav_frames(wav_bytes: bytes) -> tuple[tuple[int, int, int], bytes]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        audio_info = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
        frames = wf.readframes(wf.getnframes())
    return audio_info, frames


def _make_silence(audio_info: tuple[int, int, int], seconds: float) -> bytes:
    nchannels, sampwidth, framerate = audio_info
    num_frames = max(0, int(framerate * seconds))
    return b"\x00" * (num_frames * nchannels * sampwidth)


def _make_soft_beep(
    audio_info: tuple[int, int, int],
    freq_hz: float = 880.0,
    duration_sec: float = 0.28,
    volume: float = 0.22,
) -> bytes:
    """Tạo tiếng bíp êm kiểu bài nghe DELF bằng sóng sin có fade-in/fade-out mượt."""
    nchannels, sampwidth, framerate = audio_info
    if sampwidth != 2:
        return _make_silence(audio_info, duration_sec)

    total_samples = int(framerate * duration_sec)
    fade_samples = max(1, int(framerate * 0.025))
    max_amp = int(32767 * volume)
    buf = bytearray()

    for i in range(total_samples):
        env = 1.0
        if i < fade_samples:
            env = i / fade_samples
        elif i > total_samples - fade_samples:
            env = max(0.0, (total_samples - i) / fade_samples)

        sample_val = int(max_amp * env * math.sin(2.0 * math.pi * freq_hz * i / framerate))
        packed = struct.pack("<h", sample_val)
        for _ in range(nchannels):
            buf.extend(packed)

    return bytes(buf)


def _pack_wav(audio_info: tuple[int, int, int], pcm_frames: bytes) -> bytes:
    nchannels, sampwidth, framerate = audio_info
    out_io = io.BytesIO()
    with wave.open(out_io, "wb") as out_wf:
        out_wf.setnchannels(nchannels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(framerate)
        out_wf.writeframes(pcm_frames)
    return out_io.getvalue()


def time_stretch_pcm(
    pcm_bytes: bytes,
    audio_info: tuple[int, int, int],
    speed: float,
) -> bytes:
    """Chỉnh tốc độ giọng nói bằng WSOLA (giữ nguyên cao độ & biểu cảm gốc)."""
    clamped_speed = max(MIN_SPEED, min(MAX_SPEED, float(speed)))
    nchannels, sampwidth, sample_rate = audio_info
    if abs(clamped_speed - 1.0) < 1e-3 or sampwidth != 2 or nchannels != 1:
        return pcm_bytes

    pcm = np.frombuffer(pcm_bytes, dtype=np.int16)
    if len(pcm) < 1024:
        return pcm_bytes

    x = pcm.astype(np.float32)
    win_len = int(sample_rate * 0.036)  # Cửa sổ 36ms tối ưu cho giọng nói
    if win_len % 2 == 1:
        win_len += 1
    hop_out = win_len // 2
    hop_in = hop_out * clamped_speed
    search_rad = int(sample_rate * 0.012)  # Tìm pha khớp trong +-12ms
    window = np.hanning(win_len).astype(np.float32)

    out_len = int(round(len(x) / clamped_speed)) + win_len
    y = np.zeros(out_len, dtype=np.float32)
    w_sum = np.zeros(out_len, dtype=np.float32)

    y[:win_len] += x[:win_len] * window
    w_sum[:win_len] += window

    in_pos_f = hop_in
    out_pos = hop_out
    prev_in_end = win_len
    max_in_start = len(x) - win_len

    while int(round(in_pos_f)) + search_rad < max_in_start and out_pos + win_len <= out_len:
        target = int(round(in_pos_f))
        nat_start = prev_in_end - hop_out
        if nat_start < 0 or nat_start + win_len > len(x):
            best_pos = target
        else:
            ref = x[nat_start : nat_start + win_len]
            lo = max(0, target - search_rad)
            hi = min(max_in_start, target + search_rad)
            if hi <= lo:
                best_pos = target
            else:
                cand = np.lib.stride_tricks.sliding_window_view(x[lo : hi + win_len], win_len)
                scores = cand @ ref
                norms = np.linalg.norm(cand, axis=1) + 1e-6
                best_pos = lo + int(np.argmax(scores / norms))

        frame = x[best_pos : best_pos + win_len]
        y[out_pos : out_pos + win_len] += frame * window
        w_sum[out_pos : out_pos + win_len] += window

        prev_in_end = best_pos + win_len
        in_pos_f += hop_in
        out_pos += hop_out

    valid = w_sum > 1e-4
    y[valid] /= w_sum[valid]
    y = y[: out_pos + hop_out]
    stretched = np.clip(np.round(y), -32768, 32767).astype(np.int16)
    return stretched.tobytes()


def assemble_pcm_with_mode(
    dialogue_pcm: bytes,
    audio_info: tuple[int, int, int],
    speed: float = DEFAULT_SPEED,
    delf_mode: bool = False,
    delf_pause_sec: float = 6.0,
) -> tuple[bytes, float]:
    """Chỉnh tốc độ phần lời thoại rồi ghép khoảng lặng / bíp DELF (bíp luôn chuẩn tần số)."""
    paced_pcm = time_stretch_pcm(dialogue_pcm, audio_info, speed)
    final_pcm = bytearray()

    if delf_mode:
        beep_1 = _make_soft_beep(audio_info, freq_hz=880.0, duration_sec=0.26)
        beep_2 = _make_soft_beep(audio_info, freq_hz=1046.5, duration_sec=0.24)
        final_pcm.extend(_make_silence(audio_info, 0.4))
        final_pcm.extend(beep_1)
        final_pcm.extend(_make_silence(audio_info, 0.8))
        final_pcm.extend(paced_pcm)
        final_pcm.extend(_make_silence(audio_info, max(2.0, min(30.0, delf_pause_sec))))
        final_pcm.extend(beep_1)
        final_pcm.extend(_make_silence(audio_info, 0.14))
        final_pcm.extend(beep_2)
        final_pcm.extend(_make_silence(audio_info, 0.8))
        final_pcm.extend(paced_pcm)
        final_pcm.extend(_make_silence(audio_info, 0.6))
    else:
        final_pcm.extend(_make_silence(audio_info, 0.3))
        final_pcm.extend(paced_pcm)
        final_pcm.extend(_make_silence(audio_info, 0.4))

    nchannels, sampwidth, framerate = audio_info
    duration_sec = len(final_pcm) / (framerate * nchannels * sampwidth)
    return bytes(final_pcm), duration_sec


def encode_pcm_output(
    pcm_frames: bytes,
    audio_info: tuple[int, int, int],
    bitrate_kbps: int = 128,
) -> tuple[bytes, str, str]:
    """Mã hóa PCM sang MP3 (tự dự phòng WAV nếu môi trường không có lameenc)."""
    nchannels, sampwidth, framerate = audio_info
    if lameenc is not None and sampwidth == 2:
        encoder = lameenc.Encoder()
        encoder.set_bit_rate(bitrate_kbps)
        encoder.set_in_sample_rate(framerate)
        encoder.set_channels(nchannels)
        encoder.set_quality(2)
        mp3_bytes = bytes(encoder.encode(pcm_frames) + encoder.flush())
        return mp3_bytes, "audio/mpeg", "mp3"

    return _pack_wav(audio_info, pcm_frames), "audio/wav", "wav"


def wav_to_mp3(wav_bytes: bytes, bitrate_kbps: int = 128) -> bytes:
    """Chuyển dữ liệu WAV PCM 16-bit sang MP3 gọn nhẹ (không cần ffmpeg)."""
    if lameenc is None:
        raise RuntimeError("Thư viện lameenc chưa được cài đặt.")
    audio_info, pcm_frames = _extract_wav_frames(wav_bytes)
    nchannels, sampwidth, framerate = audio_info
    if sampwidth != 2:
        raise ValueError("Chỉ hỗ trợ chuyển đổi WAV 16-bit PCM sang MP3.")

    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate_kbps)
    encoder.set_in_sample_rate(framerate)
    encoder.set_channels(nchannels)
    encoder.set_quality(2)  # 2 = chất lượng cao
    return bytes(encoder.encode(pcm_frames) + encoder.flush())


def _synthesize_group(
    client: genai.Client,
    group: list[DialogueTurn],
    voice_by_speaker: dict[str, str],
    tts_model: str,
) -> bytes:
    unique_speakers: list[str] = []
    for turn in group:
        if turn.speaker not in unique_speakers:
            unique_speakers.append(turn.speaker)

    if len(unique_speakers) == 1:
        speaker = unique_speakers[0]
        content_items: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": turn.text,
                "annotations": [
                    {
                        "type": "speech_metadata",
                        "style": turn.style,
                    }
                ],
            }
            for turn in group
        ]
        speech_config: Any = [{"voice": voice_by_speaker[speaker]}]
    else:
        content_items = [
            {
                "type": "text",
                "text": turn.text,
                "annotations": [
                    {
                        "type": "speech_metadata",
                        "speaker": turn.speaker,
                        "style": turn.style,
                    }
                ],
            }
            for turn in group
        ]
        speech_config = {
            "speakers": [
                {"speaker": sp, "voice": voice_by_speaker[sp]} for sp in unique_speakers
            ]
        }

    response = client.interactions.create(
        model=tts_model,
        input=[{"type": "user_input", "content": content_items}],
        response_format={"type": "audio"},
        generation_config={"speech_config": speech_config},
        store=False,
    )
    if not isinstance(response, interactions.Interaction):
        raise RuntimeError("Phản hồi TTS API không phải dạng Interaction.")
    if not response.output_audio or not response.output_audio.data:
        raise RuntimeError("TTS API không trả về dữ liệu audio.")
    return base64.b64decode(response.output_audio.data)


def synthesize_script(
    client: genai.Client,
    script: DirectedScript,
    tts_model: str = DEFAULT_TTS_MODEL,
    delf_mode: bool = False,
    delf_pause_sec: float = 6.0,
    speed: float = DEFAULT_SPEED,
) -> SynthesisResult:
    """Chuyển DirectedScript thành audio hoàn chỉnh (giữ biểu cảm, hỗ trợ chỉnh tốc độ & DELF 2 lần)."""
    voice_by_speaker = {sp.name: sp.voice for sp in script.speakers}
    groups = group_turns_for_tts(script)

    raw_segments: list[tuple[bytes, float]] = []
    for idx, group in enumerate(groups):
        wav_bytes = _synthesize_group(client, group, voice_by_speaker, tts_model)
        # Khoảng nghỉ giữa các nhóm nhân vật
        pause_after = min(1.5, max(0.4, group[-1].pause_after_sec)) if idx < len(groups) - 1 else 0.0
        raw_segments.append((wav_bytes, pause_after))

    first_info, _ = _extract_wav_frames(raw_segments[0][0])
    dialogue_pcm = bytearray()

    for wav_bytes, pause_after in raw_segments:
        audio_info, frames = _extract_wav_frames(wav_bytes)
        if audio_info != first_info:
            raise RuntimeError("Các đoạn audio có thông số WAV không khớp nhau.")
        dialogue_pcm.extend(frames)
        if pause_after > 0:
            dialogue_pcm.extend(_make_silence(first_info, pause_after))

    clamped_speed = max(MIN_SPEED, min(MAX_SPEED, float(speed)))
    dialogue_pcm_bytes = bytes(dialogue_pcm)
    final_pcm, duration_sec = assemble_pcm_with_mode(
        dialogue_pcm=dialogue_pcm_bytes,
        audio_info=first_info,
        speed=clamped_speed,
        delf_mode=delf_mode,
        delf_pause_sec=delf_pause_sec,
    )
    wav_out = _pack_wav(first_info, final_pcm)

    return SynthesisResult(
        wav_bytes=wav_out,
        dialogue_pcm=dialogue_pcm_bytes,
        audio_info=first_info,
        duration_sec=duration_sec,
        script=script,
        tts_api_calls=len(groups),
        delf_mode=delf_mode,
        speed=clamped_speed,
    )


def generate_french_audio(
    raw_text: str,
    api_key: str | None = None,
    level: LevelType = "A1",
    tone: ToneType = "expressive",
    include_title: bool = False,
    delf_mode: bool = False,
    delf_pause_sec: float = 6.0,
    speed: float = DEFAULT_SPEED,
    voice_overrides: dict[str, str] | None = None,
    tts_model: str = DEFAULT_TTS_MODEL,
) -> SynthesisResult:
    """Hàm trọn gói 1 bước: nhận text tiếng Pháp thô -> trả về audio biểu cảm đúng tốc độ."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("Thiếu GEMINI_API_KEY.")

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    script = direct_script(
        client=client,
        raw_text=raw_text,
        level=level,
        tone=tone,
        include_title=include_title,
        voice_overrides=voice_overrides,
    )
    return synthesize_script(
        client=client,
        script=script,
        tts_model=tts_model,
        delf_mode=delf_mode,
        delf_pause_sec=delf_pause_sec,
        speed=speed,
    )
