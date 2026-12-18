"""The pod waits until Alembic is at head before serving work."""

from __future__ import annotations

from store_listing.db.wait_for_schema import (
    current_revision,
    schema_ready,
    wait_for_schema,
)


class _Cursor:
    def __init__(self, rows: list[tuple[object, ...] | None]) -> None:
        self._rows = list(rows)
        self.queries: list[str] = []

    def execute(self, sql: str, _params=None) -> None:
        self.queries.append(sql)

    def fetchone(self):
        return self._rows.pop(0) if self._rows else None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _Conn:
    def __init__(self, rows: list[tuple[object, ...] | None]) -> None:
        self._rows = rows

    def cursor(self):
        return _Cursor(self._rows)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class TestCurrentRevision:
    def test_missing_alembic_table_is_none(self) -> None:
        def connect():
            return _Conn([None])

        assert current_revision(connect) is None

    def test_a_stamped_database_returns_the_revision(self) -> None:
        def connect():
            return _Conn([(1,), ("0001_baseline",)])

        assert current_revision(connect) == "0001_baseline"


class TestSchemaReady:
    def test_ready_when_current_matches_expected(self) -> None:
        def connect():
            return _Conn([(1,), ("0001_baseline",)])

        assert schema_ready(connect, expected="0001_baseline") is True

    def test_not_ready_when_current_differs(self) -> None:
        def connect():
            return _Conn([(1,), ("older",)])

        assert schema_ready(connect, expected="0001_baseline") is False


class TestWaitForSchema:
    def test_returns_true_when_already_ready(self) -> None:
        calls = {"n": 0}

        def connect():
            calls["n"] += 1
            return _Conn([(1,), ("0001_baseline",)])

        ready = wait_for_schema(
            connect_fn=connect,
            expected="0001_baseline",
            timeout_seconds=5,
            interval_seconds=1,
            sleep=lambda _seconds: None,
        )
        assert ready is True
        assert calls["n"] == 1

    def test_returns_false_when_the_wait_runs_out(self) -> None:
        def connect():
            return _Conn([None])

        sleeps: list[float] = []
        ready = wait_for_schema(
            connect_fn=connect,
            expected="0001_baseline",
            timeout_seconds=0,
            interval_seconds=1,
            sleep=sleeps.append,
        )
        assert ready is False
