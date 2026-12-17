# Lyrious

Lyrious is a local-first companion prototype intended to become the software core of a small physical device.

This first milestone is deliberately modest: a local chat interface, an Ollama model connection, conversation history, and explicit persistent memories. It is a development prototype, not a finished companion or production-ready device runtime.

## Design constraints

- Local by default. The app talks to an Ollama server on this machine.
- No cloud inference, analytics, telemetry, external fonts, CDNs, or third-party Python packages.
- Conversations and memories are stored in a local SQLite database.
- Memories are only saved when explicitly requested in this version.
- The server binds to 127.0.0.1, not the local network.
- The core uses Python's standard library so it can later be moved to a small Linux computer.

## Requirements

- Python 3.10+
- Ollama installed and running
- A chat model pulled in Ollama, such as qwen3:4b

## Run

```bash
ollama serve
ollama pull qwen3:4b
python -m lyrious
```

Open http://127.0.0.1:8765.

Optional environment variables:

- `LYRIOUS_MODEL`: Ollama model name (default: `qwen3:4b`)
- `LYRIOUS_OLLAMA_URL`: Ollama chat endpoint (default: `http://127.0.0.1:11434/api/chat`)
- `LYRIOUS_HOST`: bind address (default: `127.0.0.1`; do not expose publicly)
- `LYRIOUS_PORT`: local web port (default: `8765`)
- `LYRIOUS_DATA_DIR`: data directory (default: `~/.lyrious`)

## Memory

In chat, use `remember: <fact>` to save a memory. Use the Memories panel to review or delete saved memories. The model receives saved memories as context, but this version does not silently extract or infer memories.

## Current limits

- Text only: no microphone, speaker, camera, smart-home, or ESP32 integration yet.
- No autonomous actions or background monitoring.
- No cloud fallback.
- Model quality and speed depend on the Ollama model and host hardware.
- The local web server has no authentication. It is intended for localhost use only.

## Project direction

Keep the runtime small and modular. Add hardware, voice, and integrations only when each has a clear purpose and permission model. Do not treat model fine-tuning or unrestricted self-modification as the definition of learning; memory and feedback should remain inspectable and controllable.
