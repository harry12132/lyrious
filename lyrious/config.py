import os
from pathlib import Path

HOST = os.environ.get("LYRIOUS_HOST", "127.0.0.1")
PORT = int(os.environ.get("LYRIOUS_PORT", "8765"))
MODEL = os.environ.get("LYRIOUS_MODEL", "qwen3:4b")
OLLAMA_URL = os.environ.get(
    "LYRIOUS_OLLAMA_URL", "http://127.0.0.1:11434/api/chat"
)
DATA_DIR = Path(os.environ.get("LYRIOUS_DATA_DIR", str(Path.home() / ".lyrious")))
DB_PATH = DATA_DIR / "lyrious.sqlite3"
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_REQUEST_BYTES = 32_000
MAX_MESSAGE_CHARS = 8_000
