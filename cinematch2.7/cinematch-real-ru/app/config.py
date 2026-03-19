from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(slots=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "CineMatch 2.0 RU")
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'cinematch.db').as_posix()}")
    jwt_secret_key: str = os.getenv("JWT_SECRET_KEY", secrets.token_urlsafe(32))
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24 * 7
    default_language: str = os.getenv("DEFAULT_LANGUAGE", "ru-RU")
    discover_pages: int = int(os.getenv("DISCOVER_PAGES", "6"))
    sentence_model_name: str = os.getenv("SENTENCE_MODEL_NAME", "all-MiniLM-L6-v2")
    tmdb_api_key: str | None = os.getenv("TMDB_API_KEY") or None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
