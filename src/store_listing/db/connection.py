"""Shared database URL helpers for migrations and readiness checks."""

from __future__ import annotations

import os
from urllib.parse import quote_plus


def database_url() -> str:
    """SQLAlchemy URL for the app database, built from DATABASE_* env vars."""
    host = os.environ.get("DATABASE_HOST") or "localhost"
    port = os.environ.get("DATABASE_PORT") or "5432"
    name = os.environ.get("DATABASE_NAME") or "store_listing"
    user = os.environ.get("DATABASE_USER") or ""
    password = os.environ.get("DATABASE_PASSWORD") or ""
    return f"postgresql+psycopg2://{quote_plus(user)}:{quote_plus(password)}@{host}:{port}/{name}"
