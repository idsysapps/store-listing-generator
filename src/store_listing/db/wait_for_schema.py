"""Waits until Alembic migrations have reached head.

The schema migration runs as a post-upgrade hook, so a new pod can start
before the migration has finished. The pod waits here instead of failing its
first query, and it never waits forever: after the timeout the pod starts
anyway and the failing query says what is wrong.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from typing import Any, Final

import psycopg2
from alembic.script import ScriptDirectory

from store_listing.db.migrate import alembic_config

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS: Final[int] = 120
DEFAULT_INTERVAL_SECONDS: Final[int] = 3


def connect() -> Any:
    """A connection to the database the app uses."""
    return psycopg2.connect(
        host=os.environ.get("DATABASE_HOST") or "localhost",
        port=int(os.environ.get("DATABASE_PORT") or 5432),
        dbname=os.environ.get("DATABASE_NAME") or "store_listing",
        user=os.environ.get("DATABASE_USER"),
        password=os.environ.get("DATABASE_PASSWORD"),
    )


def head_revision() -> str:
    """The Alembic head revision id packaged with this build."""
    script = ScriptDirectory.from_config(alembic_config())
    heads = script.get_heads()
    if len(heads) != 1:
        raise RuntimeError(f"Expected exactly one Alembic head, found {heads!r}")
    return heads[0]


def current_revision(connect_fn: Callable[[], Any] = connect) -> str | None:
    """The revision recorded in alembic_version, or None if missing."""
    with connect_fn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name = 'alembic_version'"
        )
        if cur.fetchone() is None:
            return None
        cur.execute("SELECT version_num FROM alembic_version LIMIT 1")
        row = cur.fetchone()
    return None if row is None else str(row[0])


def schema_ready(
    connect_fn: Callable[[], Any] = connect,
    expected: str | None = None,
) -> bool:
    """True when the database is stamped at the expected Alembic head."""
    want = expected if expected is not None else head_revision()
    return current_revision(connect_fn) == want


def wait_for_schema(
    connect_fn: Callable[[], Any] = connect,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    interval_seconds: int = DEFAULT_INTERVAL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    expected: str | None = None,
) -> bool:
    """Wait until Alembic is at head.

    True when the schema is ready, False when the wait ran out.
    """
    want = expected if expected is not None else head_revision()
    deadline = time.monotonic() + timeout_seconds

    while True:
        try:
            current = current_revision(connect_fn)
            if current == want:
                logger.info("The database schema is ready at %s", want)
                return True
            logger.info(
                "Waiting for the database schema: current=%s expected=%s",
                current,
                want,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("The database is not ready yet: %s", e)

        if time.monotonic() >= deadline:
            logger.error(
                "The database schema is still not ready after %s seconds",
                timeout_seconds,
            )
            return False

        sleep(interval_seconds)


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    wait_for_schema()
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
