from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

OPENAQ_BASE_URL = os.getenv("OPENAQ_BASE_URL", "https://api.openaq.org/v3")
OPENAQ_ARCHIVE_BASE_URL = "https://openaq-data-archive.s3.amazonaws.com"

DEFAULT_LOCATION_ID = 8541
DEFAULT_LOCATION_LABEL = "Torino - Rubino"
DEFAULT_CITY = "Turin, Italy"
DEFAULT_TIMEZONE = "Europe/Rome"
DEFAULT_TARGET_POLLUTANT = "pm25"
COMPARISON_POLLUTANTS = ["pm10", "no2", "o3"]
ALL_POLLUTANTS = [DEFAULT_TARGET_POLLUTANT, *COMPARISON_POLLUTANTS]

DEFAULT_START_DATE = "2024-01-01"
DEFAULT_END_DATE = "2025-12-31"


def load_environment() -> None:
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return

    try:
        from dotenv import load_dotenv

        load_dotenv(env_file)
        return
    except ImportError:
        pass

    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def ensure_directories() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def get_api_key() -> str | None:
    load_environment()
    key = os.getenv("OPENAQ_API_KEY")
    return key if key and key != "your_openaq_api_key_here" else None
