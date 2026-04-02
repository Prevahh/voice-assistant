#!/usr/bin/env python3
"""Pipecat voice bot with SmallWebRTC + FastAPI for voice-ui-kit frontend."""

import asyncio
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.pipeline.runner import PipelineRunner
from pipecat.services.whisper.stt import WhisperSTTService, Model
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCRequestHandler,
    SmallWebRTCRequest,
    SmallWebRTCPatchRequest,
    IceCandidate,
)

from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO")

SYSTEM_PROMPT = """\
You are a helpful voice assistant. Keep responses short and conversational — \
one to three sentences unless asked for more detail. Be friendly and natural.\
"""

OLLAMA_MODEL = "qwen2.5:14b-instruct"
WHISPER_MODEL = Model.DISTIL_MEDIUM_EN
PIPER_VOICE = "en_US-hfc_male-medium"
MODELS_DIR = Path(__file__).parent / "models"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

request_handler = SmallWebRTCRequestHandler()


async def run_bot(webrtc_connection):
    transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            audio_in_channels=1,
            audio_out_channels=1,
        ),
    )

    stt = WhisperSTTService(model=WHISPER_MODEL, device="cpu", no_speech_prob=0.4)
    llm = OLLamaLLMService(model=OLLAMA_MODEL)
    tts = PiperTTSService(voice_id=PIPER_VOICE, download_dir=str(MODELS_DIR))

    context = OpenAILLMContext(
        messages=[{"role": "system", "content": SYSTEM_PROMPT}],
    )
    context_aggregator = llm.create_context_aggregator(context)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))
    runner = PipelineRunner()

    logger.info("Bot pipeline started")
    await runner.run(task)


@app.post("/start")
async def start(request: Request):
    body = await request.json()
    # Only pass fields SmallWebRTCRequest expects
    filtered = {k: body[k] for k in ("sdp", "type", "pc_id", "restart_pc", "request_data") if k in body}
    webrtc_request = SmallWebRTCRequest.from_dict(filtered)
    answer = await request_handler.handle_web_request(webrtc_request, run_bot)
    return JSONResponse(content=answer)


@app.patch("/start")
async def patch(request: Request):
    body = await request.json()
    patch_request = SmallWebRTCPatchRequest(
        pc_id=body["pc_id"],
        candidates=[IceCandidate(**c) for c in body["candidates"]],
    )
    await request_handler.handle_patch_request(patch_request)
    return JSONResponse(content={"status": "ok"})


if __name__ == "__main__":
    logger.info("Starting voice bot server on 127.0.0.1:8766")
    uvicorn.run(app, host="127.0.0.1", port=8766)
