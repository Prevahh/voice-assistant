#!/usr/bin/env python3
"""Voice assistant WebSocket server: Whisper STT → Ollama LLM → Piper TTS.

Accepts raw 16-bit PCM audio from browser, returns WAV audio + JSON transcripts.
"""

import asyncio
import io
import json
import struct
import sys
import wave
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from loguru import logger

from faster_whisper import WhisperModel
from openai import OpenAI
from piper import PiperVoice

logger.remove()
logger.add(sys.stderr, level="INFO")

SYSTEM_PROMPT = """\
You are a helpful voice assistant. Keep responses short and conversational — \
one to three sentences unless asked for more detail. Be friendly and natural.\
"""

OLLAMA_MODEL = "qwen2.5:14b-instruct"
MODELS_DIR = Path(__file__).parent / "models"
SAMPLE_RATE = 16000

# --- Load models at startup ---
logger.info("Loading Whisper model...")
whisper_model = WhisperModel("distil-medium.en", device="cuda", compute_type="float16")
logger.info("Whisper ready")

logger.info("Loading Piper TTS model...")
piper_voice = PiperVoice.load(
    str(MODELS_DIR / "en_US-hfc_male-medium.onnx"),
    str(MODELS_DIR / "en_US-hfc_male-medium.onnx.json"),
)
logger.info("Piper ready")

ollama = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

app = FastAPI()


@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent / "ui" / "index.html")


def transcribe(audio_bytes: bytes) -> str:
    """Run Whisper STT on raw 16-bit PCM audio."""
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    segments, _ = whisper_model.transcribe(audio_np, language="en", vad_filter=True)
    text = " ".join(seg.text for seg in segments).strip()
    return text


def generate_response(messages: list[dict]) -> str:
    """Get LLM response from Ollama."""
    resp = ollama.chat.completions.create(
        model=OLLAMA_MODEL,
        messages=messages,
        stream=False,
    )
    return resp.choices[0].message.content


def synthesize(text: str) -> bytes:
    """Generate WAV audio from text using Piper."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(piper_voice.config.sample_rate)
        piper_voice.synthesize(text, wf)
    return buf.getvalue()


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("Client connected")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    audio_buffer = bytearray()
    silence_frames = 0
    speaking = False
    SILENCE_THRESHOLD = 500  # RMS threshold for silence detection
    SILENCE_DURATION = 30  # ~30 chunks of silence before processing (~1.5s at 4096 samples)

    try:
        while True:
            data = await websocket.receive()

            if "bytes" in data and data["bytes"]:
                chunk = data["bytes"]
                samples = np.frombuffer(chunk, dtype=np.int16)
                rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2))

                if rms > SILENCE_THRESHOLD:
                    speaking = True
                    silence_frames = 0
                    audio_buffer.extend(chunk)
                elif speaking:
                    silence_frames += 1
                    audio_buffer.extend(chunk)

                    if silence_frames >= SILENCE_DURATION and len(audio_buffer) > SAMPLE_RATE:
                        # User stopped speaking — process
                        speaking = False
                        silence_frames = 0
                        pcm_data = bytes(audio_buffer)
                        audio_buffer.clear()

                        # Run STT in thread pool
                        loop = asyncio.get_event_loop()
                        user_text = await loop.run_in_executor(None, transcribe, pcm_data)

                        if not user_text or len(user_text.strip()) < 2:
                            continue

                        logger.info(f"User: {user_text}")
                        await websocket.send_text(json.dumps({
                            "type": "transcript", "role": "user", "text": user_text
                        }))

                        messages.append({"role": "user", "content": user_text})

                        # Generate LLM response
                        bot_text = await loop.run_in_executor(None, generate_response, messages)
                        logger.info(f"Bot: {bot_text}")
                        messages.append({"role": "assistant", "content": bot_text})

                        await websocket.send_text(json.dumps({
                            "type": "transcript", "role": "assistant", "text": bot_text
                        }))

                        # Synthesize and send audio
                        wav_bytes = await loop.run_in_executor(None, synthesize, bot_text)
                        await websocket.send_bytes(wav_bytes)

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
