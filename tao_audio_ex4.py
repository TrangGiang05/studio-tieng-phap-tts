import base64
import io
import os
import sys
import wave
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import interactions, types

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
OUTPUT_WAV = BASE_DIR / "ex4_dialogue_a1_v2.wav"

MODEL_NAME = "gemini-3.8-flash-tts"


def extract_wav_frames(wav_bytes: bytes) -> tuple[tuple[int, int, int], bytes]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        audio_info = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
        frames = wf.readframes(wf.getnframes())
    return audio_info, frames


def make_silence(audio_info: tuple[int, int, int], seconds: float) -> bytes:
    nchannels, sampwidth, framerate = audio_info
    num_frames = int(framerate * seconds)
    return b"\x00" * (num_frames * nchannels * sampwidth)


def synthesize_audio(
    client: genai.Client,
    content_items: list[dict[str, Any]],
    speech_config: Any,
) -> bytes:
    response = client.interactions.create(
        model=MODEL_NAME,
        input=[{"type": "user_input", "content": content_items}],
        response_format={"type": "audio"},
        generation_config={"speech_config": speech_config},
    )
    if not isinstance(response, interactions.Interaction):
        raise RuntimeError("Phản hồi API không phải dạng Interaction.")
    if not response.output_audio or not response.output_audio.data:
        raise RuntimeError("API không trả về dữ liệu audio.")
    return base64.b64decode(response.output_audio.data)


def main() -> None:
    load_dotenv(ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "DAN_API_KEY_CUA_BAN_VAO_DAY":
        print("Chưa có GEMINI_API_KEY trong file d:\\TiengPhap\\.env")
        print("Hãy mở d:\\TiengPhap\\.env, dán API key của bạn rồi chạy lại.")
        sys.exit(1)

    include_intro = "--intro" in sys.argv
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )

    segments: list[tuple[str, bytes, float]] = []

    if include_intro:
        print("Đang tạo câu dẫn mở bài...")
        intro_wav = synthesize_audio(
            client,
            content_items=[
                {
                    "type": "text",
                    "text": "Exercice quatre. <short pause> Écoute et complète ce dialogue.",
                    "annotations": [
                        {
                            "type": "speech_metadata",
                            "style": (
                                "warm, clear French female teacher announcing a classroom "
                                "listening exercise, measured A1 learner pace, standard French"
                            ),
                        }
                    ],
                }
            ],
            speech_config=[{"voice": "Sulafat"}],
        )
        segments.append(("Intro", intro_wav, 1.2))

    print("Đang tạo đoạn hội thoại Amine & Kenza (phiên bản biểu cảm)...")
    dialogue_kids_wav = synthesize_audio(
        client,
        content_items=[
            {
                "type": "text",
                "text": "Qu'est-ce que tu as dans ton cartable, Kenza ?",
                "annotations": [
                    {
                        "type": "speech_metadata",
                        "speaker": "Amine",
                        "style": (
                            "playful, genuinely curious and expressive, lively melody with "
                            "a clear rising pitch at the end of the question, speaking slightly "
                            "slowly and clearly"
                        ),
                    }
                ],
            },
            {
                "type": "text",
                "text": (
                    "J'ai TOUTES mes affaires : <short pause> des livres, "
                    "trois cahiers, et une trousse !"
                ),
                "annotations": [
                    {
                        "type": "speech_metadata",
                        "speaker": "Kenza",
                        "style": (
                            "bright, enthusiastic and proud, smiling voice with expressive "
                            "upbeat French intonation while listing items, clear and slightly slow"
                        ),
                    }
                ],
            },
            {
                "type": "text",
                "text": "Tes crayons de couleur sont TRÈS jolis !",
                "annotations": [
                    {
                        "type": "speech_metadata",
                        "speaker": "Amine",
                        "style": (
                            "delighted, impressed and warmly admiring, expressive rising "
                            "enthusiasm on the compliment, smiling tone, clear and slightly slow"
                        ),
                    }
                ],
            },
        ],
        speech_config={
            "speakers": [
                {"speaker": "Amine", "voice": "Puck"},
                {"speaker": "Kenza", "voice": "Leda"},
            ]
        },
    )
    segments.append(("Amine & Kenza", dialogue_kids_wav, 0.8))

    print("Đang tạo lời cô giáo (La maîtresse - phiên bản biểu cảm)...")
    teacher_wav = synthesize_audio(
        client,
        content_items=[
            {
                "type": "text",
                "text": (
                    "Les enfants ! <short pause> Mettez vos objets sous la table, "
                    "et regardez le tableau."
                ),
                "annotations": [
                    {
                        "type": "speech_metadata",
                        "style": (
                            "warm, lively and engaging French schoolteacher calling her "
                            "students' attention with bright rising energy on 'Les enfants', "
                            "then giving a clear, encouraging classroom instruction at an "
                            "easy-to-follow pace"
                        ),
                    }
                ],
            }
        ],
        speech_config=[{"voice": "Sulafat"}],
    )
    segments.append(("La maîtresse", teacher_wav, 0.4))

    print("Đang ghép các đoạn thành file WAV hoàn chỉnh...")
    first_info, _ = extract_wav_frames(segments[0][1])
    nchannels, sampwidth, framerate = first_info
    combined_frames = bytearray()
    combined_frames.extend(make_silence(first_info, 0.3))

    for _, wav_bytes, pause_after in segments:
        audio_info, frames = extract_wav_frames(wav_bytes)
        if audio_info != first_info:
            raise RuntimeError("Các đoạn audio có thông số WAV không khớp nhau.")
        combined_frames.extend(frames)
        combined_frames.extend(make_silence(first_info, pause_after))

    with wave.open(str(OUTPUT_WAV), "wb") as out_wf:
        out_wf.setnchannels(nchannels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(framerate)
        out_wf.writeframes(bytes(combined_frames))

    duration_sec = len(combined_frames) / (framerate * nchannels * sampwidth)
    print(f"Hoàn tất! Đã lưu file: {OUTPUT_WAV} ({duration_sec:.1f} giây)")


if __name__ == "__main__":
    main()
