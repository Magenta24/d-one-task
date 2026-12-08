"""Central configuration. Everything that might change between environments lives here
and can be overridden with environment variables (or a .env file)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# --- Data locations -------------------------------------------------------
RAW_DIR = Path(os.getenv("CIRS_RAW_DIR", ROOT / "data" / "raw"))
INDEX_DIR = Path(os.getenv("CIRS_INDEX_DIR", ROOT / "data" / "index"))
# Reports submitted at runtime (POST /api/reports). Separate from the original data.
SUBMISSIONS_DIR = Path(os.getenv("CIRS_SUBMISSIONS_DIR", ROOT / "data" / "submissions"))

# --- HTTP API -------------------------------------------------------------
APP_VERSION = "0.2.0"
# If set, DELETE /api/reports/{id} (retracting a submitted report) requires
# "Authorization: Bearer <API_TOKEN>". Chat and submission stay open, like the CIRS form.
API_TOKEN = os.getenv("API_TOKEN", "")

REPORTS_CSV = RAW_DIR / "CIRS_Meldungen_synthetic.csv"
# Short, stable document keys -> file name. The key is what appears in citations.
GUIDANCE_PDFS = {
    "ICPS": RAW_DIR / "icps_full_report_WHO_Klassifikation.pdf",
    "WHO-MedSafety": RAW_DIR / "WHO-UHC-SDS-2019.10-eng.pdf",
}

# --- LLM (OpenRouter, OpenAI-compatible API) -------------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
ASSISTANT_MODEL = os.getenv("ASSISTANT_MODEL", "openai/gpt-4o-mini")
TEMPERATURE = float(os.getenv("ASSISTANT_TEMPERATURE", "0.2"))
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "8"))
# Comma-separated backup models. OpenRouter switches to them automatically if the main
# model errors or is rate-limited (common for shared ":free" pools).
FALLBACK_MODELS = [m.strip() for m in os.getenv("ASSISTANT_FALLBACK_MODELS", "").split(",") if m.strip()]
# Our own retry on HTTP 429, with waits of 5, 10, 20, 40 s ... (on top of OpenRouter's fallback).
RATE_LIMIT_RETRIES = int(os.getenv("RATE_LIMIT_RETRIES", "4"))

# --- Embeddings (local, multilingual: German reports vs. English/German questions) ---
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")

# --- PDF chunking ---------------------------------------------------------
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
