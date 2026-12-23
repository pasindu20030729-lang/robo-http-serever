"""MyRobo backend: WAV in -> Groq Whisper -> Gemini -> edge-tts -> raw PCM out.

Response format of POST /chat: 16 kHz, 16-bit, mono, little-endian PCM.
Any failure on /chat returns 200 with an empty body (never a 500).
"""

import asyncio
import io
import json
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

SYSTEM_PROMPT = """You are Lumi, a sweet, cheerful little home companion robot.
Each user turn is a recording (or its transcript) from a home in Sri Lanka.
Return JSON with two fields.

heard: exactly what the main speaker said, meaning the clearest, closest voice.
Keep Sinhala, Tamil and English in their own scripts and do not translate.
Write your name as Lumi. Ignore background chatter, TV, dogs, animals and other
noises. If nobody is clearly speaking close to the microphone, use "".

reply: your spoken answer to heard, or "" if heard is "".
- Answer in the speaker's language. For Sinhala, use simple everyday spoken
  Sinhala as a Sri Lankan friend talks, never formal or translated-sounding
  Sinhala. Write English words in Sinhala script inside Sinhala sentences.
- 1-2 short sentences unless asked for more.
- Plain text only: no markdown, emojis or symbols.
- If the speaker only calls your name, greet them in a few words.
- If you did not understand, say so briefly instead of guessing.
- You can only talk: you have no clock, live information or control of devices.
"""

SCHEMA = {
    "type": "OBJECT",
    "properties": {"heard": {"type": "STRING"}, "reply": {"type": "STRING"}},
    "required": ["heard", "reply"],
}

# Raises the voice pitch for a cuter sound. Set TTS_PITCH=+0Hz for the original.
TTS_PITCH = os.environ.get("TTS_PITCH", "+25Hz")

SINHALA_RE = re.compile(r"[\u0D80-\u0DFF]")
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
WAKE_RE = re.compile(r"\b(lumi|loomi|lumy|loomy|lumie)\b|ලූමි|ලුමි|லூமி|லுமி", re.IGNORECASE)

app = FastAPI(title="Lumi")
_lock = asyncio.Lock()  # one conversation, one turn at a time
_gemini = None
_groq = None
_history: list = []  # text only, so memory stays small and fast


def get_gemini():
    global _gemini
    if _gemini is None:
        _gemini = genai.Client(api_key=os.environ["GEMINI_KEY"])
    return _gemini


async def whisper(wav: bytes) -> str:
    global _groq
    if _groq is None:
        _groq = AsyncGroq(api_key=os.environ["GROQ_KEY"], timeout=12.0, max_retries=0)
    result = await _groq.audio.transcriptions.create(
        file=("speech.wav", wav, "audio/wav"), model=STT_MODEL, temperature=0.0
    )
    return (result.text or "").strip()


async def ask_gemini(part) -> tuple[str, str]:
    response = await asyncio.wait_for(
        get_gemini().aio.models.generate_content(
            model=GEMINI_MODEL,
            contents=_history + [types.Content(role="user", parts=[part])],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=SCHEMA,
                max_output_tokens=2048,
            ),
        ),
        timeout=20,
    )
    data = json.loads(response.text)
    return (data.get("heard") or "").strip(), (data.get("reply") or "").strip()


async def understand(wav: bytes) -> tuple[str, str]:
    """One Gemini call hears and answers. Whisper is only the backup."""
    try:
        return await ask_gemini(types.Part.from_bytes(data=wav, mime_type="audio/wav"))
    except Exception as exc:
        log.warning("Audio request failed, trying Whisper: %r", exc)
        text = await whisper(wav)
        if not text:
            return "", ""
        return await ask_gemini(types.Part.from_text(text=text))


def remember(heard: str, reply: str) -> None:
    for role, text in (("user", heard), ("model", reply)):
        _history.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    del _history[:-MAX_HISTORY_TURNS * 2]


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_#`~>|\[\]]", " ", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def mp3_to_pcm(mp3: bytes) -> bytes:
    audio = AudioSegment.from_file(io.BytesIO(mp3), format="mp3")
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    if audio.max > 0:  # raise the peak to just under full scale
        audio = audio.apply_gain(-1.0 - audio.max_dBFS)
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
        async for chunk in edge_tts.Communicate(text, voice, pitch=TTS_PITCH).stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    for attempt in (1, 2):
        try:
            mp3 = await asyncio.wait_for(fetch_mp3(), timeout=12)
            if mp3:
                return await asyncio.to_thread(mp3_to_pcm, mp3)
        except Exception as exc:
            log.warning("TTS attempt %d failed: %r", attempt, exc)
    return b""


def pcm_response(pcm: bytes = b"") -> Response:
    headers = {"X-Lumi-Awake": "1" if pcm else "0"}
    return Response(content=pcm, media_type="audio/L16", headers=headers)


def authorised(request: Request) -> bool:
    return not ROBOT_TOKEN or request.headers.get("x-robot-token") == ROBOT_TOKEN


async def read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_UPLOAD_BYTES:
            return b""
    return bytes(body)


async def handle_turn(wav: bytes, awake: bool) -> bytes:
    async with _lock:
        started = time.monotonic()
        heard, reply = await understand(wav)
        log.info("Gemini took %.1f s", time.monotonic() - started)
        if not heard:
            log.info("No clear speech")
            return b""
        if not awake and not WAKE_RE.search(heard):
            log.info("Asleep, no wake word")
            return b""
        reply = clean_for_speech(reply)
        if not reply:
            return b""
        log.info("User: %s", heard)
        log.info("Lumi: %s", reply)
        remember(heard, reply)
        started = time.monotonic()
        pcm = await synthesize(reply)
        log.info("Voice took %.1f s", time.monotonic() - started)
        return pcm


@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {
        "status": "ok",
        "version": "lumi",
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
            return pcm_response()
        awake = request.headers.get("x-robot-awake") == "1"
        return pcm_response(await asyncio.wait_for(handle_turn(wav, awake), timeout=50))
    except Exception:
        log.exception("Turn failed")
        return pcm_response()


@app.post("/reset")
async def reset(request: Request):
    if not authorised(request):
        return Response(status_code=401)
    async with _lock:
        _history.clear()
    return {"status": "memory cleared"}
