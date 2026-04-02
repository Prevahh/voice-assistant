#!/usr/bin/env python3
"""Local STT + TTS + Vision HTTP service for the Swift frontend."""

import base64
import io
import struct
import subprocess
import tempfile
import sys
import wave
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from faster_whisper import WhisperModel
from loguru import logger
from piper import PiperVoice

logger.remove()
logger.add(sys.stderr, level="INFO")

MODELS_DIR = Path(__file__).parent / "models"

logger.info("Loading Whisper model...")
whisper = WhisperModel("distil-medium.en", device="cpu", compute_type="int8")
logger.info("Whisper ready")

logger.info("Loading Piper TTS model...")
piper = PiperVoice.load(
    str(MODELS_DIR / "en_US-hfc_male-medium.onnx"),
    str(MODELS_DIR / "en_US-hfc_male-medium.onnx.json"),
)
PIPER_RATE = piper.config.sample_rate
logger.info(f"Piper ready (sample rate: {PIPER_RATE})")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    audio_bytes = await file.read()

    # Parse WAV manually to handle both PCM (format 1) and IEEE float (format 3)
    buf = io.BytesIO(audio_bytes)
    try:
        with wave.open(buf, "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            sample_width = wf.getsampwidth()
            channels = wf.getnchannels()

        if sample_width == 2:
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sample_width == 4:
            audio = np.frombuffer(frames, dtype=np.float32)
        else:
            return JSONResponse({"error": "Unsupported sample width"}, status_code=400)
    except wave.Error:
        # Float32 WAV (format 3) — parse manually
        buf.seek(0)
        raw = buf.read()
        # Find 'data' chunk
        data_idx = raw.find(b'data')
        if data_idx == -1:
            return JSONResponse({"error": "Invalid WAV"}, status_code=400)
        data_size = struct.unpack('<I', raw[data_idx + 4:data_idx + 8])[0]
        pcm_data = raw[data_idx + 8:data_idx + 8 + data_size]
        audio = np.frombuffer(pcm_data, dtype=np.float32)
        # Read channels from WAV header
        channels = struct.unpack('<H', raw[22:24])[0]

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    segments, _ = whisper.transcribe(audio, language="en", vad_filter=True)
    text = " ".join(seg.text for seg in segments).strip()
    logger.info(f"STT: {text}")
    return JSONResponse({"text": text})


@app.post("/tts")
async def tts(request: dict):
    text = request.get("text", "")
    if not text:
        return JSONResponse({"error": "No text"}, status_code=400)

    logger.info(f"TTS: {text}")

    # Generate audio via Piper
    chunks = list(piper.synthesize(text))
    pcm_float32 = np.concatenate([c.audio_float_array for c in chunks]).tobytes()

    logger.info(f"TTS audio: {len(pcm_float32)} bytes")

    from fastapi.responses import Response
    return Response(content=pcm_float32, media_type="application/octet-stream")


@app.post("/screenshot")
async def screenshot():
    from PIL import Image as PILImage

    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as f:
        result = subprocess.run(["grim", f.name], capture_output=True)
        if result.returncode != 0:
            return JSONResponse({"error": "Screenshot failed"}, status_code=500)

        img = PILImage.open(f.name)

    # Downscale to max 1280px wide for faster vision processing
    max_width = 1280
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(img.height * ratio)), PILImage.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    img_bytes = buf.getvalue()

    b64 = base64.b64encode(img_bytes).decode("utf-8")
    logger.info(f"Screenshot: {img.width}x{img.height}, {len(img_bytes)} bytes")
    return JSONResponse({"image": b64})


if __name__ == "__main__":
    logger.info("Starting STT+TTS+Vision service on 127.0.0.1:8769")
    uvicorn.run(app, host="127.0.0.1", port=8769)
