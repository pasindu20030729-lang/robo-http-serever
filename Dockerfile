FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "fastapi>=0.115,<1" \
    "uvicorn>=0.30,<1" \
    "google-genai>=1.20,<3" \
    "groq>=0.18,<2" \
    "edge-tts>=7.2,<8" \
    "pydub==0.25.1"

WORKDIR /app
COPY server.py .

RUN useradd --create-home robo
USER robo

EXPOSE 8000

# One worker only: the conversation memory lives in this process.
CMD ["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
