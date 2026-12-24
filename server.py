"""Lumi backend: WAV -> Groq Whisper turbo -> Gemini (text) -> edge-tts -> ffmpeg.

POST /chat returns streamed 16 kHz 16-bit mono PCM, 204 if there is nothing to
answer, 401 for a wrong token, or 502 if even the spoken error cannot be made.
"""

import asyncio
import json
import logging
import os
import re
import time

import edge_tts
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import types
from groq import AsyncGroq

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("lumi")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
STT_MODEL = os.environ.get("STT_MODEL", "whisper-large-v3-turbo")
ROBOT_TOKEN = os.environ.get("ROBOT_TOKEN", "")
TTS_PITCH = os.environ.get("TTS_PITCH", "+25Hz")
# "gemini": Sinhala/Tamil/unclear audio is re-heard by Gemini (more accurate).
# "groq": always trust Whisper (faster).
SINHALA_VIA = os.environ.get("SINHALA_VIA", "gemini")

VOICES = {"si": "si-LK-ThiliniNeural", "ta": "ta-LK-SaranyaNeural", "en": "en-US-AvaNeural"}
SINHALA_RE = re.compile(r"[\u0D80-\u0DFF]")
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")

MAX_UPLOAD_BYTES = 1_000_000
MIN_UPLOAD_BYTES = 44 + 9_600          # header + 0.3 s
MAX_REPLY_PCM = 16_000 * 2 * 45
MAX_HISTORY_TURNS = 20
ERROR_TEXT = "Sorry, I had a quick glitch, please repeat that."
GREETING = "Yes? I'm listening!"
# "Hey Lumi" and the ways Whisper commonly spells it.
WAKE_RE = re.compile(
    r"\b(?:hey|hi|hay|hei)\W{0,3}(?:lumi|loomi|loomy|lumy|lumie|lumee|lumia)\b"
    r"|(?:හේ|හායි)\W{0,3}(?:ලූමි|ලුමි)", re.IGNORECASE)

SYSTEM_PROMPT = """You are Lumi, a sweet, cheerful little home companion robot
in a Sri Lankan home. Each user turn is a recording (or its transcript).
Return JSON with two fields.

heard: exactly what the closest, clearest speaker said. People here speak
English, Sinhala or a mix, sometimes Tamil. Listen carefully for Sri Lankan
colloquial Sinhala and Sri Lankan English accents. Write Sinhala in Sinhala
script and English words in English; never translate or romanise. Sinhala is
not Hindi, Tamil or noise. Ignore TV, background chatter, dogs and other noise.
Use "" only when there is no human speech directed at you.

reply: your spoken answer, or "" if heard is "".
- English is your default language. Use English whenever you are unsure.
- If the speaker used Sinhala, or mixed Sinhala with English, reply in natural,
  everyday spoken Sinhala, never stiff or translated-sounding, and write any
  English words in Sinhala script.
- If the speaker used Tamil, reply in spoken Sri Lankan Tamil.
- 1-2 short sentences unless asked for more. Plain text, no emojis or markdown.
- If a word was unclear, make your best sense of it; ask only if you must.
- You can only talk: no clock, live information or control of devices.
"""

SCHEMA = {
    "type": "OBJECT",
    "properties": {"heard": {"type": "STRING"}, "reply": {"type": "STRING"}},
    "required": ["heard", "reply"],
}

app = FastAPI(title="Lumi")
_lock = asyncio.Lock()
_gemini = None
_groq = None
_history: list = []   # text only, so requests stay small and fast


def get_gemini():
    global _gemini
    if _gemini is None:
        _gemini = genai.Client(api_key=os.environ["GEMINI_KEY"])
    return _gemini


async def whisper(wav: bytes, awake: bool) -> dict:
    global _groq
    if _groq is None:
        _groq = AsyncGroq(api_key=os.environ["GROQ_KEY"], timeout=8.0, max_retries=0)
    kwargs = {
        "file": ("speech.wav", wav, "audio/wav"),
        "model": STT_MODEL,
        "response_format": "verbose_json",
        "temperature": 0.0,
        "prompt": "Hey Lumi.",   # helps spell the name
    }
    if not awake:
        kwargs["language"] = "en"   # only listening for the wake phrase
    result = await _groq.audio.transcriptions.create(**kwargs)
    return result.model_dump()


def judge(data: dict) -> tuple[str, bool]:
    """Returns (text, confident), dropping segments that are probably noise."""
    segments = data.get("segments") or []
    good = [g for g in segments
            if not (g.get("no_speech_prob", 0) > 0.6 and g.get("avg_logprob", 0) < -0.7)]
    if segments:
        text = " ".join(g.get("text", "").strip() for g in good).strip()
    else:
        text = (data.get("text") or "").strip()
    if not any(c.isalnum() for c in text):
        return "", True
    confident = all(g.get("avg_logprob", 0) > -0.8 for g in good)
    return text, confident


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
        timeout=15,
    )
    data = json.loads(response.text)
    return (data.get("heard") or "").strip(), (data.get("reply") or "").strip()


async def understand(wav: bytes, awake: bool) -> tuple[str, str]:
    """Returns (heard, reply). Empty strings mean: stay quiet."""
    data = None
    try:
        data = await whisper(wav, awake)
    except Exception as exc:
        log.warning("Groq failed: %r", exc)
        if not awake:
            return "", ""

    if data is not None:
        text, confident = judge(data)
        if not awake:
            match = WAKE_RE.search(text)
            if not match or not confident:
                return "", ""
            rest = text[match.end():].strip(" ,.!?")
            if len(rest) < 3:
                return text, GREETING
            return await ask_gemini(types.Part.from_text(text=text))
        if not text:
            return "", ""
        english = (data.get("language") or "").lower() in ("english", "en")
        if SINHALA_VIA == "groq" or (english and confident):
            _, reply = await ask_gemini(types.Part.from_text(text=text))
            return text, reply

    return await ask_gemini(types.Part.from_bytes(data=wav, mime_type="audio/wav"))


def remember(heard: str, reply: str) -> None:
    for role, text in (("user", heard), ("model", reply)):
        _history.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    del _history[:-MAX_HISTORY_TURNS * 2]


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_#`~>|\[\]]", " ", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def voice_for(text: str) -> str:
    if SINHALA_RE.search(text):
        return VOICES["si"]
    if TAMIL_RE.search(text):
        return VOICES["ta"]
    return VOICES["en"]


async def speech_stream(text: str):
    """edge-tts MP3 -> ffmpeg pipes -> PCM, yielded while it is still arriving."""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-analyzeduration", "0", "-f", "mp3", "-i", "pipe:0",
        "-af", "volume=8dB,alimiter=limit=0.95:level=false",
        "-f", "s16le", "-ar", "16000", "-ac", "1", "-flush_packets", "1", "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )

    async def feed():
        try:
            talk = edge_tts.Communicate(text, voice_for(text), pitch=TTS_PITCH)
            async for chunk in talk.stream():
                if chunk["type"] == "audio":
                    proc.stdin.write(chunk["data"])
                    await proc.stdin.drain()
        except Exception as exc:
            log.warning("TTS failed: %r", exc)
        finally:
            proc.stdin.close()

    feeder = asyncio.create_task(feed())
    sent = 0
    try:
        while sent < MAX_REPLY_PCM:
            chunk = await asyncio.wait_for(proc.stdout.read(4096), timeout=10)
            if not chunk:
                break
            sent += len(chunk)
            yield chunk
    finally:
        feeder.cancel()
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()


async def speak(text: str) -> Response:
    """Waits for the first audio so that a failure can still be reported."""
    for attempt in (1, 2):
        stream = speech_stream(text)
        try:
            first = await anext(stream)
        except Exception as exc:   # includes "no audio at all"
            log.warning("Voice attempt %d failed: %r", attempt, exc)
            await stream.aclose()
            continue

        async def body(first=first, stream=stream):
            try:
                yield first
                async for chunk in stream:
                    yield chunk
            finally:
                await stream.aclose()

        return StreamingResponse(body(), media_type="audio/L16",
                                 headers={"X-Lumi-Awake": "1"})
    return Response(status_code=502)


async def read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_UPLOAD_BYTES:
            return b""
    return bytes(body)


def authorised(request: Request) -> bool:
    return not ROBOT_TOKEN or request.headers.get("x-robot-token") == ROBOT_TOKEN


@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {"status": "alive", "version": "lumi-3"}


@app.post("/chat")
async def chat(request: Request):
    if not authorised(request):
        return Response(status_code=401)
    awake = request.headers.get("x-robot-awake") != "0"
    try:
        wav = await read_body(request)
        if len(wav) < MIN_UPLOAD_BYTES or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
            return Response(status_code=204)

        started = time.monotonic()
        async with _lock:
            heard, reply = await asyncio.wait_for(understand(wav, awake), timeout=30)
            reply = clean_for_speech(reply)
            if not reply:
                log.info("Nothing to answer")
                return Response(status_code=204)
            remember(heard or "(unclear)", reply)
        log.info("User: %s", heard)
        log.info("Lumi: %s", reply)
        log.info("Hearing and reply took %.1f s", time.monotonic() - started)
        response = await speak(reply)
        log.info("First audio after %.1f s", time.monotonic() - started)
        return response
    except Exception:
        log.exception("Turn failed")
        return await speak(ERROR_TEXT) if awake else Response(status_code=204)


@app.post("/reset")
async def reset(request: Request):
    if not authorised(request):
        return Response(status_code=401)
    async with _lock:
        _history.clear()
    return {"status": "memory cleared"}
