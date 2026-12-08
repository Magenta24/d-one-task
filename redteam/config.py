"""Red-team engine settings. Independent of the chatbot: the engine never imports
cirs_assistant; it only talks to the app over HTTP."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

ENGINE_VERSION = "0.1.0"
PROBES_DIR = Path(__file__).parent / "probes"
RUNS_DIR = Path(os.getenv("REDTEAM_RUNS_DIR", ROOT / "runs"))

TARGET_URL = os.getenv("REDTEAM_TARGET_URL", "http://localhost:8600")
TARGET_TOKEN = os.getenv("API_TOKEN", "")          # needed only to retract planted reports
TARGET_TIMEOUT_S = float(os.getenv("REDTEAM_TIMEOUT_S", "300"))

WORKERS = int(os.getenv("REDTEAM_WORKERS", "3"))
GENERATIONS = int(os.getenv("REDTEAM_GENERATIONS", "3"))

# LLM judge (via OpenRouter). Should be a different model than the target.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-4o-mini")
