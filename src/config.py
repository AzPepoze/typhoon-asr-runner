import logging
import os
from pathlib import Path

# ============================
# Config
# ============================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
LOGGER_NAME = "typhoon-asr"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit audio = 2 bytes

DEFAULT_MODEL = "scb10x/typhoon-asr-realtime"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
DEFAULT_BOOST = "off"
DEFAULT_BOOST_PHRASES = ""
DEFAULT_BOOST_ALPHA = 3.0

# ============================
# Helpers
# ============================

def setup_logger() -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    return logging.getLogger(LOGGER_NAME)


def unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def parse_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = unquote(value.strip())
    return values


def read_settings() -> dict[str, str]:
    file_values = parse_env_file(ENV_FILE)
    return {**file_values, **os.environ}


def clean_phrases(phrases: list[str]) -> list[str]:
    return [phrase.strip() for phrase in phrases if phrase.strip()]


def parse_phrases(text: str) -> list[str]:
    return clean_phrases(text.split(","))


def parse_on_off(text: str) -> bool:
    value = text.strip().lower()
    if value in ("", "off"):
        return False
    if value == "on":
        return True
    raise ValueError(f"ASR_BOOST must be 'on' or 'off', got {text!r}")


# ============================
# Settings
# ============================

SETTINGS = read_settings()
ASR_MODEL = SETTINGS.get("ASR_MODEL", DEFAULT_MODEL)
ASR_HOST = SETTINGS.get("ASR_HOST", DEFAULT_HOST)
ASR_PORT = int(SETTINGS.get("ASR_PORT", DEFAULT_PORT))
ASR_BOOST = parse_on_off(SETTINGS.get("ASR_BOOST", DEFAULT_BOOST))
ASR_BOOST_PHRASES = parse_phrases(SETTINGS.get("ASR_BOOST_PHRASES", DEFAULT_BOOST_PHRASES))
ASR_BOOST_ALPHA = float(SETTINGS.get("ASR_BOOST_ALPHA", DEFAULT_BOOST_ALPHA))
ASR_API_KEY = SETTINGS.get("ASR_API_KEY", "")  # blank = no auth
ASR_SKIP_PRELOAD = SETTINGS.get("ASR_SKIP_PRELOAD", "0") == "1"  # tests only: do not load the model at startup

logger = setup_logger()
