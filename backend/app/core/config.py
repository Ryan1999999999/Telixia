"""API settings. Everything comes from the project .env (never hard-coded secrets).

The backend lives in backend/, the RAG package in src/telixia/: this module puts src/ on the
import path and loads the repository .env, so the API can be started from backend/.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # backend/app/core/config.py -> repo
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

API_VERSION = "1.0.0"


class ApiSettings:
    def __init__(self) -> None:
        from telixia.core.config import get_settings

        self.rag = get_settings()
        self.cors_origins = [
            o.strip()
            for o in os.getenv("API_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
            if o.strip()
        ]
        self.load_models_at_startup = os.getenv("API_LOAD_MODELS", "1") == "1"

    @property
    def database_url(self):
        """postgresql+asyncpg URL built from the POSTGRES_* variables (or DATABASE_URL if set)."""
        from sqlalchemy.engine import URL

        if os.getenv("DATABASE_URL"):
            return os.getenv("DATABASE_URL")
        s = self.rag
        return URL.create(
            "postgresql+asyncpg",
            username=s.postgres_user,
            password=s.postgres_password.get_secret_value(),
            host=s.postgres_host,
            port=s.postgres_port,
            database=s.postgres_db,
        )


@lru_cache
def get_api_settings() -> ApiSettings:
    return ApiSettings()
