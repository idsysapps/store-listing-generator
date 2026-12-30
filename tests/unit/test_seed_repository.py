from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from unittest.mock import patch

from store_listing.ingest.trends.google_trends import DatabaseClient
from store_listing.orchestration.design_briefs import BriefableCandidate
from store_listing.orchestration.promotion import (
    BRIEF_SEED_COOLDOWN_DAYS,
    ActiveSeed,
    SeedCandidate,
)


class FakeCursor:
    def __init__(self) -> None:
        self.fetchone_value: object = None
        self.fetchall_value: list = []
        self.executed_params: list = []
        self.rowcount: int = 1

    def execute(self, sql: str, params: tuple | None = None) -> None:
        self.executed_params.append((sql, params))

    def fetchone(self):
        return self.fetchone_value

    def fetchall(self):
        return self.fetchall_value

    def __enter__(self) -> "FakeCursor":  # noqa: PYI034
        return self

    def __exit__(self, *args) -> None:
        return None


class FakeMetaConn:
    def __init__(self, cursor: FakeCursor) -> None:
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def __enter__(self) -> "FakeMetaConn":  # noqa: PYI034
        return self

    def __exit__(self, *args) -> None:
        return None


@contextmanager
def connected_db(cursor: FakeCursor) -> Iterator[tuple[DatabaseClient, FakeMetaConn]]:
    """Yield a DatabaseClient whose connect() is stubbed for the duration of the call."""
    conn = FakeMetaConn(cursor)
    db = DatabaseClient()
    with patch.object(DatabaseClient, "connect", return_value=conn):
        yield db, conn


def test_insert_trend_query_defaults_source_to_google() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (1,)
    with connected_db(cursor) as (db, _conn):
        db.insert_trend_query("hoodie", "funny hoodie")

    sql, params = cursor.executed_params[0]
    assert "source" in sql
    assert params == ("hoodie", "funny hoodie", "google")


def test_insert_trend_query_accepts_explicit_source() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (1,)
    with connected_db(cursor) as (db, _conn):
        db.insert_trend_query("#pickleball", "#pickleballgift", source="tiktok")

    sql, params = cursor.executed_params[0]
    assert "source" in sql
    assert params == ("#pickleball", "#pickleballgift", "tiktok")


def test_insert_trend_score_defaults_source_to_google() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (1,)
    with connected_db(cursor) as (db, _conn):
        db.insert_trend_score(query_id=1, score=75, delta=10, region="US", query_type="rising")

    sql, params = cursor.executed_params[0]
    assert "source" in sql
    assert params[5] == "google"


def test_insert_trend_score_accepts_explicit_source() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (1,)
    with connected_db(cursor) as (db, _conn):
        db.insert_trend_score(query_id=1, score=75, delta=10, region="US", source="tiktok")

    _sql, params = cursor.executed_params[0]
    assert params[5] == "tiktok"


def test_upsert_seed_candidate_returns_id() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (7,)
    with connected_db(cursor) as (db, _conn):
        result = db.upsert_seed_candidate(
            source_seed="hoodie",
            query="matching hoodie",
            source="google",
            query_type="rising",
            score=0,
            delta=12000,
            promotion_score=12000,
        )

    assert result == 7
    assert any(
        "seed_candidates" in sql and "ON CONFLICT (query)" in sql
        for sql, _ in cursor.executed_params
    )
    sql = next(
        sql
        for sql, _ in cursor.executed_params
        if "seed_candidates" in sql and "ON CONFLICT (query)" in sql
    )
    assert "query_type = EXCLUDED.query_type" in sql
    assert "source = EXCLUDED.source" in sql


def test_upsert_seed_candidate_returns_existing_when_conflict_locked() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = None
    with connected_db(cursor) as (db, _conn):
        result = db.upsert_seed_candidate(
            source_seed="hoodie",
            query="matching hoodie",
            source="google",
            query_type="top",
            score=50,
            delta=0,
            promotion_score=50,
        )

    candidate_sql = [sql for sql, _ in cursor.executed_params if "seed_candidates" in sql]
    assert result is None
    assert len(candidate_sql) == 2  # insert then fallback select


def test_list_pending_candidates_returns_seed_candidates() -> None:
    cursor = FakeCursor()
    cursor.fetchall_value = [
        (1, "mom shirt", "google", "rising", 0, 12000, 12000, "pending", "christmas family shirt"),
        (2, "pickleball", "google", "top", 80, 0, 80, "pending", ""),
    ]
    with connected_db(cursor) as (db, _conn):
        result = db.list_pending_candidates()

    assert result == [
        SeedCandidate(
            id=1,
            query="mom shirt",
            source="google",
            query_type="rising",
            score=0,
            delta=12000,
            promotion_score=12000,
            status="pending",
            source_seed="christmas family shirt",
        ),
        SeedCandidate(
            id=2,
            query="pickleball",
            source="google",
            query_type="top",
            score=80,
            delta=0,
            promotion_score=80,
            status="pending",
            source_seed="",
        ),
    ]
    sql, _params = cursor.executed_params[0]
    assert "source_seed" in sql


def test_list_trend_seeds_with_parent_reads_the_stored_parent() -> None:
    cursor = FakeCursor()
    cursor.fetchall_value = [(9, "christmas family shirt")]
    with connected_db(cursor) as (db, _conn):
        assert db.list_trend_seeds_with_parent() == [(9, "christmas family shirt")]

    sql, _params = cursor.executed_params[0]
    assert "source_seed" in sql
    assert "origin = 'trend'" in sql


def test_assign_seed_season_sets_the_event_and_the_window() -> None:
    cursor = FakeCursor()
    with connected_db(cursor) as (db, _conn):
        db.assign_seed_season(9, "christmas", date(2026, 12, 25))

    sql, params = cursor.executed_params[0]
    assert "origin = 'event'" in sql
    assert params == ("christmas", date(2026, 12, 25), 9)


def test_cross_seed_counts_groups_by_query() -> None:
    cursor = FakeCursor()
    cursor.fetchall_value = [("pickleball", 2), ("mom shirt", 1)]
    with connected_db(cursor) as (db, _conn):
        assert db.cross_seed_counts() == {"pickleball": 2, "mom shirt": 1}


def test_list_active_seeds_returns_only_active() -> None:
    cursor = FakeCursor()
    cursor.fetchall_value = [
        (1, "hoodie", 0, "evergreen", None, None),
        (2, "gift", 0, "trend", None, None),
    ]
    with connected_db(cursor) as (db, _conn):
        result = db.list_active_seeds()

    assert result == [
        ActiveSeed(id=1, query="hoodie", promotion_score=0, origin="evergreen"),
        ActiveSeed(id=2, query="gift", promotion_score=0, origin="trend"),
    ]


def test_count_active_seeds_counts_unarchived() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (42,)
    with connected_db(cursor) as (db, _conn):
        assert db.count_active_seeds() == 42


def test_insert_active_seed_returns_id() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (3,)
    with connected_db(cursor) as (db, _conn):
        result = db.insert_active_seed(query="running", promotion_score=100, candidate_id=9)

    assert result == 3
    sql, params = cursor.executed_params[0]
    assert "ON CONFLICT (query)" in sql
    assert params == ("running", 100, 9, "trend", None, None)


def test_insert_active_seed_reactivates_an_archived_calendar_seed() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (12,)
    with connected_db(cursor) as (db, _conn):
        result = db.insert_active_seed(
            query="new years eve shirt",
            promotion_score=0,
            candidate_id=None,
            origin="calendar",
            theme="new_years_eve",
            seasonal_window_end=date(2026, 12, 31),
        )

    sql, _params = cursor.executed_params[0]
    assert result == 12
    assert "archived_at = NULL" in sql
    assert "calendar" in sql


def test_insert_active_seed_reactivates_an_archived_evergreen_seed() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (8,)
    with connected_db(cursor) as (db, _conn):
        result = db.insert_active_seed(
            query="cat lover shirt",
            promotion_score=4000,
            candidate_id=None,
            origin="evergreen",
            theme="pets",
        )

    sql, _params = cursor.executed_params[0]
    assert result == 8
    assert "archived_at = NULL" in sql
    assert "evergreen" in sql


def test_insert_active_seed_reactivates_an_archived_holiday_seed() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (9,)
    with connected_db(cursor) as (db, _conn):
        result = db.insert_active_seed(
            query="christmas family shirt",
            promotion_score=4000,
            candidate_id=None,
            origin="event",
            theme="christmas",
            seasonal_window_end=date(2027, 12, 25),
        )

    sql, _params = cursor.executed_params[0]
    assert result == 9
    assert "archived_at = NULL" in sql
    assert "event" in sql


def test_insert_active_seed_stays_where_the_seed_came_from() -> None:
    # The origin tells the pool whether a seed is a holiday or a standing
    # theme, so it has to be stored with the seed (issue #198).
    cursor = FakeCursor()
    cursor.fetchone_value = (3,)
    with connected_db(cursor) as (db, _conn):
        db.insert_active_seed(
            query="spooky mug",
            promotion_score=0,
            candidate_id=None,
            origin="calendar",
            theme="halloween",
            seasonal_window_end=date(2026, 10, 31),
        )

    sql, params = cursor.executed_params[0]
    assert "origin" in sql
    assert "theme" in sql
    assert params == ("spooky mug", 0, None, "calendar", "halloween", date(2026, 10, 31))


def test_insert_active_seed_allows_starter_without_candidate() -> None:
    cursor = FakeCursor()
    cursor.fetchone_value = (4,)
    with connected_db(cursor) as (db, _conn):
        result = db.insert_active_seed(query="socks", promotion_score=0, candidate_id=None)

    assert result == 4


def test_promote_candidate_marks_promoted() -> None:
    cursor = FakeCursor()
    with connected_db(cursor) as (db, _conn):
        db.promote_candidate(5)

    sql, params = cursor.executed_params[0]
    assert "status" in sql and "promoted" in sql
    assert params == (5,)


def test_archive_active_seed_marks_archived() -> None:
    cursor = FakeCursor()
    with connected_db(cursor) as (db, _conn):
        db.archive_active_seed("hoodie")

    sql, params = cursor.executed_params[0]
    assert "archived_at" in sql
    assert params == ("hoodie",)


def test_insert_product_tags_inserts_rows() -> None:
    cursor = FakeCursor()
    with connected_db(cursor) as (db, _conn):
        db.insert_product_tags(active_seed_id=7, tags=["dtf_apparel", "sublimation"])

    assert len(cursor.executed_params) == 2
    sql_1, params_1 = cursor.executed_params[0]
    _sql_2, params_2 = cursor.executed_params[1]
    assert "seed_product_tags" in sql_1
    assert params_1 == (7, "dtf_apparel")
    assert params_2 == (7, "sublimation")


def test_insert_product_tags_returns_count() -> None:
    cursor = FakeCursor()
    with connected_db(cursor) as (db, _conn):
        result = db.insert_product_tags(active_seed_id=7, tags=["dtf_apparel"])

    assert result == 1


def test_insert_product_tags_empty_list_returns_zero() -> None:
    cursor = FakeCursor()
    with connected_db(cursor) as (db, _conn):
        result = db.insert_product_tags(active_seed_id=7, tags=[])

    assert result == 0
    assert len(cursor.executed_params) == 0


def test_list_active_seeds_by_tag_filters() -> None:
    cursor = FakeCursor()
    cursor.fetchall_value = [(1, "dad jokes shirt", 5000)]
    with connected_db(cursor) as (db, _conn):
        result = db.list_active_seeds_by_tag("dtf_apparel")

    assert result == [ActiveSeed(id=1, query="dad jokes shirt", promotion_score=5000)]
    sql, params = cursor.executed_params[0]
    assert "seed_product_tags" in sql
    assert params == ("dtf_apparel",)


def test_list_recent_brief_concepts_returns_the_stored_concepts() -> None:
    # The brief prompt is told what the store already has, so the model can
    # write something else (issue #270).
    cursor = FakeCursor()
    cursor.fetchall_value = [
        ("A paper crane unfolding into a real crane",),
        ("A raccoon caught mid-heist",),
    ]
    with connected_db(cursor) as (db, _conn):
        result = db.list_recent_brief_concepts(30)

    assert result == [
        "A paper crane unfolding into a real crane",
        "A raccoon caught mid-heist",
    ]
    sql, params = cursor.executed_params[0]
    assert "design_briefs" in sql
    assert "review_status" not in sql
    assert params == (30,)


def test_list_briefable_seeds_skips_seeds_used_inside_the_cooldown() -> None:
    # A seed that already produced a brief is offered again only after the
    # cooldown, otherwise the brief pool drains to nothing (issue #192).
    cursor = FakeCursor()
    cursor.fetchall_value = [
        (
            1,
            "halloween tote",
            "google",
            "rising",
            0,
            12000,
            12000,
            ["dtf_apparel"],
            "calendar",
            "halloween",
            date(2026, 10, 31),
        ),
    ]
    with connected_db(cursor) as (db, _conn):
        result = db.list_briefable_seeds(today=date(2026, 10, 20))

    assert result == [
        BriefableCandidate(
            active_seed_id=1,
            query="halloween tote",
            source="google",
            query_type="rising",
            score=0,
            delta=12000,
            promotion_score=12000,
            product_tags=["dtf_apparel"],
            origin="calendar",
            theme="halloween",
            seasonal_window_end=date(2026, 10, 31),
        )
    ]
    sql, params = cursor.executed_params[0]
    assert "NOT EXISTS" in sql
    assert "design_brief_sources" in sql
    assert params == (BRIEF_SEED_COOLDOWN_DAYS,)


def test_list_briefable_seeds_accepts_an_explicit_cooldown() -> None:
    cursor = FakeCursor()
    with connected_db(cursor) as (db, _conn):
        db.list_briefable_seeds(cooldown_days=3)

    _sql, params = cursor.executed_params[0]
    assert params == (3,)


def test_list_briefable_seed_ids_returns_only_the_ids() -> None:
    cursor = FakeCursor()
    cursor.fetchall_value = [
        (
            1,
            "halloween tote",
            "google",
            "rising",
            0,
            12000,
            12000,
            [],
            "calendar",
            "halloween",
            None,
        ),
        (2, "pickleball", "google", "top", 80, 0, 8000, [], "trend", None, None),
    ]
    with connected_db(cursor) as (db, _conn):
        result = db.list_briefable_seed_ids(today=date(2026, 10, 20))

    assert result == [1, 2]


def test_list_briefable_seeds_keeps_the_evergreen_seeds_of_a_halloween_month() -> None:
    # The brief batch must not be all seasonal, so the pool hands the brief
    # task a mix instead of the highest scoring seeds (issue #198).
    cursor = FakeCursor()
    cursor.fetchall_value = [
        (
            1,
            "halloween mug",
            "calendar",
            "inject",
            0,
            9000,
            9000,
            [],
            "calendar",
            "halloween",
            None,
        ),
        (2, "cat lover mug", "calendar", "inject", 0, 10, 10, [], "evergreen", "pets", None),
    ]
    with connected_db(cursor) as (db, _conn):
        result = db.list_briefable_seeds(limit=20, today=date(2026, 10, 20))

    assert [candidate.query for candidate in result] == ["halloween mug", "cat lover mug"]
