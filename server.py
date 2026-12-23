"""MyRobo backend: WAV in -> Groq Whisper -> Gemini -> edge-tts -> raw PCM out.

Response format of POST /chat: 16 kHz, 16-bit, mono, little-endian PCM.
Any failure on /chat returns 200 with an empty body (never a 500).
"""

import asyncio
import io
import logging
import os
import re
import time

import edge_tts
from fastapi import FastAPI, Request, Response
from google import genai
from google.genai import types
from groq import AsyncGroq
from pydub import AudioSegment, effects

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("myrobo")

# gemini-3.1-flash-lite-preview was retired on 25 May 2026.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
STT_MODEL = os.environ.get("STT_MODEL", "whisper-large-v3")
ROBOT_TOKEN = os.environ.get("ROBOT_TOKEN", "")  # optional shared secret
# "gemini" hears Sinhala better; "groq" uses Whisper only.
STT_PROVIDER = os.environ.get("STT_PROVIDER", "gemini").lower()

TRANSCRIBE_PROMPT = (
    "Transcribe the speech in this audio exactly as spoken. The speaker uses "
    "Sri Lankan Sinhala, Sri Lankan Tamil or English, sometimes mixed. Write "
    "Sinhala in Sinhala script, Tamil in Tamil script and English in Latin "
    "letters. Output only the spoken words. Do not translate or answer them. "
    "If there is no clear speech, output exactly NONE."
)

VOICE_SI = "si-LK-ThiliniNeural"
VOICE_EN = "en-US-AvaNeural"
VOICE_TA = "ta-LK-SaranyaNeural"

MAX_UPLOAD_BYTES = 1_000_000          # about 31 s of 16 kHz mono WAV
MIN_UPLOAD_BYTES = 44 + 9_600         # header + 0.3 s
MAX_REPLY_PCM_BYTES = 16_000 * 2 * 45  # cap speech at 45 s
MAX_HISTORY_TURNS = 20

SYSTEM_PROMPT = """You are MyRobo, a warm, cheerful home companion robot.
You talk with your family out loud, so speak like a caring human friend.

Rules:
- Reply in the language the user just used. For Sinhala (or mostly Sinhala
  mixed with English words), reply in natural spoken Sinhala written in Sinhala
  script, not formal written Sinhala and not romanised. For Tamil, reply in
  natural spoken Sri Lankan Tamil in Tamil script. For English, reply in English.
- Keep it to 1-3 short sentences unless the user asks for more, such as a story.
- Plain text only: no markdown, lists, emojis, symbols or stage directions.
- Remember what the user has told you earlier in this conversation.
- The input comes from speech recognition and may contain errors. If it makes no
  sense, gently ask the person to say it again.
- You can only talk. Never claim you switched something on, set a reminder or
  looked something up. You have no clock or live information.
"""

SINHALA_RE = re.compile(r"[\u0D80-\u0DFF]")
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
JUNK_PHRASES = {"thanks for watching", "thank you for watching", "please subscribe",
                "subtitles by the amara.org community"}

app = FastAPI(title="MyRobo")
_lock = asyncio.Lock()  # one conversation, one turn at a time
_groq = None
_gemini = None
_chat = None


def get_groq() -> AsyncGroq:
    global _groq
    if _groq is None:
        _groq = AsyncGroq(api_key=os.environ["GROQ_KEY"], timeout=15.0, max_retries=1)
    return _groq


def get_gemini():
    global _gemini
    if _gemini is None:
        _gemini = genai.Client(api_key=os.environ["GEMINI_KEY"])
    return _gemini


def new_chat(history=None):
    return get_gemini().aio.chats.create(
        model=GEMINI_MODEL,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=1024,
        ),
        history=history or [],
    )


async def whisper(wav: bytes, language: str | None = None) -> dict:
    kwargs = {
        "file": ("speech.wav", wav, "audio/wav"),
        "model": STT_MODEL,
        "response_format": "verbose_json",
        "temperature": 0.0,
    }
    if language:
        kwargs["language"] = language
    result = await get_groq().audio.transcriptions.create(**kwargs)
    return result.model_dump()


def clean_transcript(data: dict) -> str:
    segments = data.get("segments") or []
    if segments:
        parts = [
            s.get("text", "") for s in segments
            if not (s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -0.7)
        ]
        text = " ".join(p.strip() for p in parts).strip()
    else:
        text = (data.get("text") or "").strip()

    bare = text.lower().strip(" .!?,")
    if not any(c.isalnum() for c in text) or bare in JUNK_PHRASES:
        return ""
    return text


async def gemini_transcribe(wav: bytes) -> str:
    response = await asyncio.wait_for(
        get_gemini().aio.models.generate_content(
            model=GEMINI_MODEL,
            contents=[types.Part.from_bytes(data=wav, mime_type="audio/wav"),
                      TRANSCRIBE_PROMPT],
        ),
        timeout=12,
    )
    text = (response.text or "").strip()
    if text.strip(" .\"'").upper() == "NONE":
        return ""
    return clean_transcript({"text": text})


async def transcribe(wav: bytes) -> str:
    if STT_PROVIDER == "gemini":
        try:
            return await gemini_transcribe(wav)
        except Exception as exc:
            log.warning("Gemini transcription failed, using Whisper: %r", exc)
    data = await whisper(wav)
    language = (data.get("language") or "").lower()
    # Auto-detect often mistakes Sinhala for a neighbouring language.
    if language not in ("english", "en", "sinhala", "si", "tamil", "ta"):
        log.info("Detected '%s', retrying as Sinhala", language)
        data = await whisper(wav, language="si")
    return clean_transcript(data)


async def think(user_text: str) -> str:
    global _chat
    if _chat is None:
        _chat = new_chat()
    response = await asyncio.wait_for(_chat.send_message(user_text), timeout=20)
    reply = (response.text or "").strip()

    history = _chat.get_history(curated=True)
    if len(history) > MAX_HISTORY_TURNS * 2:
        trimmed = history[-MAX_HISTORY_TURNS * 2:]
        while trimmed and trimmed[0].role != "user":
            trimmed = trimmed[1:]
        _chat = new_chat(trimmed)
    return reply


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_#`~>|\[\]]", " ", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def mp3_to_pcm(mp3: bytes) -> bytes:
    audio = AudioSegment.from_file(io.BytesIO(mp3), format="mp3")
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    audio = effects.normalize(audio, headroom=0.5)  # as loud as possible without clipping
    return audio.raw_data[:MAX_REPLY_PCM_BYTES]


async def synthesize(text: str) -> bytes:
    if SINHALA_RE.search(text):
        voice = VOICE_SI
    elif TAMIL_RE.search(text):
        voice = VOICE_TA
    else:
        voice = VOICE_EN

    async def fetch_mp3() -> bytes:
        buf = bytearray()
        async for chunk in edge_tts.Communicate(text, voice).stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    for attempt in (1, 2):
        try:
            mp3 = await asyncio.wait_for(fetch_mp3(), timeout=15)
            if mp3:
                return await asyncio.to_thread(mp3_to_pcm, mp3)
            log.warning("TTS returned no audio (attempt %d)", attempt)
        except Exception as exc:
            log.warning("TTS attempt %d failed: %r", attempt, exc)
    return b""


def pcm_response(pcm: bytes = b"") -> Response:
    return Response(content=pcm, media_type="audio/L16")


def authorised(request: Request) -> bool:
    return not ROBOT_TOKEN or request.headers.get("x-robot-token") == ROBOT_TOKEN


async def read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_UPLOAD_BYTES:
            return b""
    return bytes(body)


async def handle_turn(wav: bytes) -> bytes:
    async with _lock:
        started = time.monotonic()
        text = await transcribe(wav)
        log.info("STT took %.1f s", time.monotonic() - started)
        if not text:
            log.info("No speech recognised")
            return b""
        log.info("User: %s", text)
        started = time.monotonic()
        reply = clean_for_speech(await think(text))
        log.info("Reply took %.1f s", time.monotonic() - started)
        if not reply:
            return b""
        log.info("Robot: %s", reply)
        return await synthesize(reply)


@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {
        "status": "ok",
        "model": GEMINI_MODEL,
        "keys_present": bool(os.environ.get("GEMINI_KEY") and os.environ.get("GROQ_KEY")),
    }


@app.post("/chat")
async def chat(request: Request):
    if not authorised(request):
        return Response(status_code=401)
    try:
        wav = await read_body(request)
        if len(wav) < MIN_UPLOAD_BYTES or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
            log.info("Ignored invalid or too short upload (%d bytes)", len(wav))
            return pcm_response()
        # Stay below the robot's 60 s HTTP timeout.
        return pcm_response(await asyncio.wait_for(handle_turn(wav), timeout=50))
    except Exception:
        log.exception("Turn failed")
        return pcm_response()


@app.post("/reset")
async def reset(request: Request):
    global _chat
    if not authorised(request):
        return Response(status_code=401)
    async with _lock:
        _chat = None
    return {"status": "memory cleared"}
