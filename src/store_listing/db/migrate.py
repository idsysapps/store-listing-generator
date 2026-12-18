"""Apply Alembic migrations, stamping existing DIY databases once.

The old Helm job ran an idempotent migrations.sql on every deploy. Databases
that already have the tables but no alembic_version row are stamped to the
baseline revision, then upgraded to head for any newer revisions.
"""

from __future__ import annotations

import logging
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text

from store_listing.db.connection import database_url

logger = logging.getLogger(__name__)

BASELINE_REVISION = "0001_baseline"
_ALEMBIC_INI = Path(__file__).resolve().parent / "alembic.ini"


def alembic_config() -> Config:
    """Config pointed at this package's alembic.ini."""
    cfg = Config(str(_ALEMBIC_INI))
    cfg.set_main_option("sqlalchemy.url", database_url())
    return cfg


def _table_exists(engine, table: str) -> bool:
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_name = :table"
            ),
            {"table": table},
        ).fetchone()
    return row is not None


def stamp_existing_diy_database(engine) -> bool:
    """Stamp baseline when tables exist but Alembic has never run.

    Returns True when a stamp was applied.
    """
    if _table_exists(engine, "alembic_version"):
        return False
    if not _table_exists(engine, "trend_queries"):
        return False

    logger.info(
        "Existing schema found without alembic_version; stamping %s",
        BASELINE_REVISION,
    )
    command.stamp(alembic_config(), BASELINE_REVISION)
    return True


def upgrade_to_head() -> None:
    """Stamp a DIY database if needed, then upgrade to head."""
    engine = create_engine(database_url())
    try:
        stamp_existing_diy_database(engine)
    finally:
        engine.dispose()
    command.upgrade(alembic_config(), "head")
    logger.info("Database migrations are at head")


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    upgrade_to_head()
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
