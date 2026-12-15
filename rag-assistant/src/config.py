"""Settings, read from environment variables or a .env file (see .env.example)."""
import os
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    raise SystemExit("This project needs Python 3.11 or newer. See 'Run it' in README.md.")

ROOT = Path(__file__).resolve().parent.parent

if (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

RUNBOOKS = ROOT / "data" / "runbooks"     # downloaded
DOCUMENTS = ROOT / "data" / "documents"   # your own files
ALERTS = ROOT / "data" / "alerts.json"
STORE = Path(os.getenv("VECTOR_STORE", ROOT / "vector_store"))

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_MODEL_PATH = os.getenv("EMBED_MODEL_PATH") or None  # optional local copy

# Any server with an OpenAI-style API. Leave empty to run without an LLM.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))
