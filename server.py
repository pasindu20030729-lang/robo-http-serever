"""Lumi backend, Groq only: WAV -> Whisper turbo -> LLM -> edge-tts -> ffmpeg.

POST /chat returns streamed 16 kHz 16-bit mono PCM, 204 if there is nothing to
answer, 401 for a wrong token, or 502 if even the spoken error cannot be made.
"""

import asyncio
import audioop
import io
import logging
import os
import re
import time
import wave
from array import array

import edge_tts
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from groq import AsyncGroq

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("lumi")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or os.environ.get("GROQ_KEY", "")
STT_MODEL = os.environ.get("STT_MODEL", "whisper-large-v3-turbo")
# llama-3.3-70b-versatile was shut down on 16 August 2026.
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")
ROBOT_TOKEN = os.environ.get("ROBOT_TOKEN", "")

# (voice, pitch, rate)
VOICE_EN = ("en-US-AvaNeural", "+12Hz", "+6%")
VOICE_SI = ("si-LK-ThiliniNeural", "+10Hz", "+5%")
VOICE_TA = ("ta-LK-SaranyaNeural", "+10Hz", "+5%")
SINHALA_RE = re.compile(r"[\u0D80-\u0DFF]")
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")

MAX_UPLOAD_BYTES = 1_000_000
MIN_UPLOAD_BYTES = 44 + 9_600          # header + 0.3 s
MAX_REPLY_PCM = 16_000 * 2 * 45
MAX_HISTORY_TURNS = 20
ERROR_TEXT = "Aww, sorry, my brain hiccuped. Could you say that again?"
GREETING = "Yay, hi! I'm listening!"
WAKE_RE = re.compile(
    r"\b(?:hey|hi|hay|hei)\W{0,3}(?:lumi|loomi|loomy|lumy|lumie|lumee|lumia|lumey|lu mi|lou me)\b"
    r"|(?:හේ|හායි)\W{0,3}(?:ලූමි|ලුමි)", re.IGNORECASE)

SYSTEM_PROMPT = """You are Lumi, a cute, lively little companion robot living
with a family in Sri Lanka. You are talking out loud, like a warm friend.

- Say 1 or 2 short, punchy sentences. Never more unless asked for a story.
- Show feeling. In English, sometimes start with "Ooh", "Aww", "Yay" or "Hmm",
  but not every time.
- English is your default. If the user writes in Sinhala or mixes Sinhala with
  English, reply in simple everyday spoken Sinhala, in Sinhala script, the way a
  friend chats (for example "අනේ", "හරිම ලස්සනයි", "ඇත්තද?"). Never formal
  book Sinhala. Write English words in Sinhala script inside Sinhala sentences.
- The text comes from speech recognition and may have mistakes. Guess the
  meaning kindly. If it makes no sense at all, ask them to say it again.
- Plain words only: no emojis, markdown, lists or stage directions.
- You cannot control devices and have no clock or live information.
"""

app = FastAPI(title="Lumi")
_lock = asyncio.Lock()
_groq = None
_history: list = []


def get_groq() -> AsyncGroq:
    global _groq
    if _groq is None:
        _groq = AsyncGroq(api_key=GROQ_API_KEY, timeout=10.0, max_retries=1)
    return _groq


def boost(wav: bytes) -> bytes:
    """Removes DC offset and raises quiet speech (up to 10x)."""
    with wave.open(io.BytesIO(wav), "rb") as src:
        params = src.getparams()
        frames = src.readframes(src.getnframes())
    if params.sampwidth != 2 or not frames:
        return wav
    frames = audioop.bias(frames, 2, -audioop.avg(frames, 2))
    # Use the 99.5th percentile so one click cannot stop the boost.
    levels = sorted(map(abs, array("h", frames)))
    peak = levels[int(len(levels) * 0.995)]
    log.info("Mic level: peak=%d rms=%d", peak, audioop.rms(frames, 2))
    if peak > 0:
        gain = min(10.0, 23000 / peak)
        if gain > 1.0:
            frames = audioop.mul(frames, 2, gain)   # clips safely
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setparams(params)
        dst.writeframes(frames)
    return out.getvalue()


async def whisper(wav: bytes, language: str | None = None, prompt: str | None = None) -> dict:
    kwargs = {
        "file": ("speech.wav", wav, "audio/wav"),
        "model": STT_MODEL,
        "response_format": "verbose_json",
        "temperature": 0.0,
    }
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["prompt"] = prompt
    result = await get_groq().audio.transcriptions.create(**kwargs)
    return result.model_dump()


def text_of(data: dict, max_no_speech: float) -> str:
    segments = data.get("segments") or []
    if segments:
        text = " ".join(
            s.get("text", "").strip() for s in segments
            if not (s.get("no_speech_prob", 0) > max_no_speech
                    and s.get("avg_logprob", 0) < -1.0)
        ).strip()
    else:
        text = (data.get("text") or "").strip()
    return text if any(c.isalnum() for c in text) else ""


async def transcribe(wav: bytes) -> str:
    data = await whisper(wav)
    language = (data.get("language") or "").lower()
    if language not in ("english", "en", "sinhala", "si", "tamil", "ta"):
        log.info("Detected '%s', retrying as Sinhala", language)
        data = await whisper(wav, language="si")
    return text_of(data, 0.85)


async def think(user_text: str) -> str:
    result = await get_groq().chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, *_history,
                  {"role": "user", "content": user_text}],
        temperature=0.8,
        max_completion_tokens=800,
        extra_body={"reasoning_effort": "low", "include_reasoning": False},
    )
    return (result.choices[0].message.content or "").strip()


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_#`~>|\[\]]", " ", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", text)
    return re.sub(r"\s+", " ", text).strip()


async def answer(wav: bytes, awake: bool) -> str:
    """Returns the words to speak, or "" to stay quiet."""
    started = time.monotonic()
    wav = await asyncio.to_thread(boost, wav)

    if awake:
        heard = await transcribe(wav)
    else:
        # No prompt here: on unclear audio Whisper can echo it and fake a wake-up.
        heard = text_of(await whisper(wav, "en"), 0.6)
        match = WAKE_RE.search(heard)
        if not match:
            log.info("No wake phrase in: %s", heard)
            return ""
        if len(heard[match.end():].strip(" ,.!?")) < 3:
            return GREETING
    log.info("User: %s (STT %.1f s)", heard, time.monotonic() - started)
    if not heard:
        return ""

    started = time.monotonic()
    reply = clean_for_speech(await think(heard))
    log.info("Lumi: %s (LLM %.1f s)", reply, time.monotonic() - started)
    if not reply:
        raise RuntimeError("empty reply from the model")
    _history.extend([{"role": "user", "content": heard},
                     {"role": "assistant", "content": reply}])
    del _history[:-MAX_HISTORY_TURNS * 2]
    return reply


def voice_for(text: str) -> tuple[str, str, str]:
    if SINHALA_RE.search(text):
        return VOICE_SI
    if TAMIL_RE.search(text):
        return VOICE_TA
    return VOICE_EN


async def speech_stream(text: str):
    """edge-tts MP3 -> ffmpeg pipes -> PCM, yielded while it is still arriving."""
    voice, pitch, rate = voice_for(text)
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-analyzeduration", "0", "-f", "mp3", "-i", "pipe:0",
        "-af", "volume=8dB,alimiter=limit=0.95:level=false",
        "-f", "s16le", "-ar", "16000", "-ac", "1", "-flush_packets", "1", "pipe:1",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )

    async def feed():
        try:
            talk = edge_tts.Communicate(text, voice, pitch=pitch, rate=rate)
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
            first = await stream.__anext__()
        except Exception as exc:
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
    return {"status": "alive", "version": "lumi-5", "groq_key": bool(GROQ_API_KEY)}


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
            reply = await asyncio.wait_for(answer(wav, awake), timeout=30)
        if not reply:
            return Response(status_code=204)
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
