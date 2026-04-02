#!/usr/bin/env python3
"""Fully local voice assistant: Whisper STT → Ollama LLM → Piper TTS."""

import asyncio
import sys
import warnings
from pathlib import Path

# Suppress pipecat deprecation warnings (v0.0.108 transitional API)
warnings.filterwarnings("ignore", category=DeprecationWarning)

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.pipeline.runner import PipelineRunner
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)
from pipecat.services.whisper.stt import WhisperSTTService, Model
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext

from loguru import logger

logger.remove()
logger.add(sys.stderr, level="WARNING")

SYSTEM_PROMPT = """\
You are a helpful voice assistant. Keep responses short and conversational — \
one to three sentences unless asked for more detail. Be friendly and natural.\
"""

OLLAMA_MODEL = "qwen2.5:14b-instruct"
WHISPER_MODEL = Model.DISTIL_MEDIUM_EN
PIPER_VOICE = "en_US-hfc_male-medium"
MODELS_DIR = Path(__file__).parent / "models"


async def main():
    transport = LocalAudioTransport(
        params=LocalAudioTransportParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            audio_in_channels=1,
            audio_out_channels=1,
        )
    )

    stt = WhisperSTTService(
        model=WHISPER_MODEL,
        device="cuda",
        no_speech_prob=0.4,
    )

    llm = OLLamaLLMService(model=OLLAMA_MODEL)

    tts = PiperTTSService(
        voice_id=PIPER_VOICE,
        download_dir=str(MODELS_DIR),
    )

    # Conversation context with message history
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

    task = PipelineTask(
        pipeline,
        params=PipelineParams(allow_interruptions=True),
    )

    runner = PipelineRunner()

    print("Voice assistant ready — speak into your microphone. Ctrl+C to quit.")
    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
