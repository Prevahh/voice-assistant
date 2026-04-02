# Voice Assistant

Fully local voice assistant: **Whisper STT → Ollama LLM → Piper TTS**

No cloud APIs. Everything runs on your machine.

## Stack

- **STT:** Whisper (distil-medium-en, CUDA)
- **LLM:** Ollama (qwen2.5:14b-instruct)
- **TTS:** Piper (en_US-hfc_male-medium)
- **Pipeline:** Pipecat
- **UI:** Electron (optional)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install pipecat-ai[whisper,ollama,piper,local]
```

Make sure [Ollama](https://ollama.com) is running with the model pulled:

```bash
ollama pull qwen2.5:14b-instruct
```

## Usage

**CLI:**
```bash
./run.sh
```

**Electron UI:**
```bash
cd ui && npm install
./run-gui.sh
```

## License

MIT
