import importlib
import os
from datetime import date
from unittest.mock import MagicMock, patch

import pytest
from celery.signals import worker_ready

from store_listing.orchestration.promotion import ActiveSeed


@pytest.fixture
def redis_url():
    return "redis://store-listing-store-listing-redis:6379/0"


def test_tasks_celery_app_uses_redis_url_env(redis_url: str) -> None:
    with patch.dict(os.environ, {"REDIS_URL": redis_url}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)
        assert module.celery_app.conf.broker_url == redis_url
        assert module.celery_app.conf.result_backend == redis_url


def test_tasks_celery_app_defaults_to_localhost() -> None:
    with patch.dict(os.environ, {"REDIS_URL": ""}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)
        assert module.celery_app.conf.broker_url == "redis://localhost:6379/0"
        assert module.celery_app.conf.result_backend == "redis://localhost:6379/0"


def test_fetch_trends_manual_marks_partial_when_some_seeds_fail(redis_url: str) -> None:
    """Black-box: with any failed seed, status must be partial, not success."""
    with patch.dict(os.environ, {"REDIS_URL": redis_url}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)
    with (
        patch.object(module.GoogleTrendsClient, "harvest_and_store") as mock_harvest,
    ):
        mock_harvest.return_value = (
            [object()],
            ["hoodie"],
        )
        result = module.fetch_trends_manual.run(["funny t-shirt", "hoodie"])
    assert result["status"] == "partial"
    assert result["failed_seeds"] == ["hoodie"]
    assert result["results_count"] == 1


def test_fetch_trends_manual_marks_failed_when_all_seeds_fail(redis_url: str) -> None:
    with patch.dict(os.environ, {"REDIS_URL": redis_url}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)
    with patch.object(module.GoogleTrendsClient, "harvest_and_store") as mock_harvest:
        mock_harvest.return_value = ([], ["funny t-shirt", "hoodie"])
        result = module.fetch_trends_manual.run(["funny t-shirt", "hoodie"])
    assert result["status"] == "failed"
    assert result["failed_seeds"] == ["funny t-shirt", "hoodie"]
    assert result["results_count"] == 0


def test_fetch_daily_trends_harvests_active_seeds(redis_url: str) -> None:
    """Daily harvest must feed the unified pool from active_seeds, not hardcoded seeds."""
    with patch.dict(os.environ, {"REDIS_URL": redis_url}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="hoodie", promotion_score=0),
        ActiveSeed(id=2, query="gift", promotion_score=0),
    ]
    db_mock.list_top_guiding_trends.return_value = []
    trends_mock = MagicMock()
    trends_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock) as db_patch,
        patch.object(module, "GoogleTrendsClient", return_value=trends_mock) as trends_patch,
    ):
        result = module.fetch_daily_trends.run()

    request = trends_mock.harvest_and_store.call_args.args[0]
    assert request.seed_keywords == ["hoodie", "gift"]
    assert result["status"] == "success"
    assert db_patch.call_count == 1
    assert trends_patch.call_count == 1


def test_fetch_daily_trends_falls_back_to_starter_seeds(redis_url: str) -> None:
    with patch.dict(os.environ, {"REDIS_URL": redis_url}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = []
    db_mock.list_top_guiding_trends.return_value = []
    trends_mock = MagicMock()
    trends_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "GoogleTrendsClient", return_value=trends_mock),
    ):
        module.fetch_daily_trends.run()

    request = trends_mock.harvest_and_store.call_args.args[0]
    assert request.seed_keywords == module.STARTER_SEEDS
    assert len(request.seed_keywords) > 0


def test_beat_schedule_registers_harvest_tasks(redis_url: str) -> None:
    with patch.dict(os.environ, {"REDIS_URL": redis_url}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    beat = module.celery_app.conf.beat_schedule
    assert (
        beat["daily-trend-harvest"]["task"]
        == "store_listing.orchestration.tasks.fetch_daily_trends"
    )
    assert "seed-promotion" not in beat
    assert (
        beat["seed-context-injection"]["task"]
        == "store_listing.orchestration.tasks.inject_context_seeds_task"
    )


def _reload(redis_url: str):
    with patch.dict(os.environ, {"REDIS_URL": redis_url}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        return importlib.reload(module)


def test_fetch_tiktok_trends_harvests_active_seeds(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="mom humor", promotion_score=0),
        ActiveSeed(id=2, query="pickleball", promotion_score=0),
    ]
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "TikTokClient", return_value=client_mock),
    ):
        result = module.fetch_tiktok_trends.run()

    request = client_mock.harvest_and_store.call_args.args[0]
    assert request.seed_keywords == ["mom humor", "pickleball"]
    assert result["status"] == "success"


def test_fetch_tiktok_trends_partial_when_some_fail(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="pickleball", promotion_score=0)
    ]
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([object()], ["#shirttok"])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "TikTokClient", return_value=client_mock),
    ):
        result = module.fetch_tiktok_trends.run()

    assert result["status"] == "partial"


def test_fetch_pinterest_trends_harvests_active_seeds(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="pickleball", promotion_score=0)
    ]
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "PinterestClient", return_value=client_mock),
    ):
        result = module.fetch_pinterest_trends.run()

    request = client_mock.harvest_and_store.call_args.args[0]
    assert request.seed_keywords == ["pickleball"]
    assert result["status"] == "success"


def test_fetch_marketplace_suggestions_runs_both_sources(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="mom humor", promotion_score=0),
        ActiveSeed(id=2, query="gift", promotion_score=0),
    ]
    harvester_mock = MagicMock()
    harvester_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "AutocompleteHarvester", return_value=harvester_mock),
    ):
        result = module.fetch_marketplace_suggestions.run()

    request = harvester_mock.harvest_and_store.call_args.args[0]
    assert request.seed_keywords == ["mom humor", "gift"]
    assert result["status"] == "success"


def test_fetch_x_trends_harvests_active_seeds(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="mom humor", promotion_score=0),
        ActiveSeed(id=2, query="pickleball", promotion_score=0),
    ]
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "XClient", return_value=client_mock),
    ):
        result = module.fetch_x_trends.run()

    request = client_mock.harvest_and_store.call_args.args[0]
    assert request.seed_keywords == ["mom humor", "pickleball"]
    assert result["status"] == "success"


def test_fetch_x_trends_partial_when_some_fail(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="mom humor", promotion_score=0)
    ]
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([object()], ["mom humor"])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "XClient", return_value=client_mock),
    ):
        result = module.fetch_x_trends.run()

    assert result["status"] == "partial"


def test_beat_schedule_registers_micro_trend_tasks_without_tiktok_by_default(
    redis_url: str,
) -> None:
    module = _reload(redis_url)
    beat = module.celery_app.conf.beat_schedule

    assert "tiktok-micro-trends" not in beat
    assert "instagram-micro-trends" not in beat
    assert (
        beat["pinterest-micro-trends"]["task"]
        == "store_listing.orchestration.tasks.fetch_pinterest_trends"
    )
    assert (
        beat["marketplace-suggestions"]["task"]
        == "store_listing.orchestration.tasks.fetch_marketplace_suggestions"
    )
    assert beat["x-micro-trends"]["task"] == "store_listing.orchestration.tasks.fetch_x_trends"
    assert (
        beat["reddit-micro-trends"]["task"]
        == "store_listing.orchestration.tasks.fetch_reddit_trends"
    )
    assert (
        beat["youtube-micro-trends"]["task"]
        == "store_listing.orchestration.tasks.fetch_youtube_trends"
    )


def test_beat_schedule_tiktok_registered_when_enabled(redis_url: str) -> None:
    """TikTok micro-trend harvest is opt-in (TIKTOK_ENABLED=true); when enabled
    it runs weekly (Sunday) to cap Apify spend."""
    with patch.dict(os.environ, {"REDIS_URL": redis_url, "TIKTOK_ENABLED": "true"}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    beat = module.celery_app.conf.beat_schedule
    assert (
        beat["tiktok-micro-trends"]["task"]
        == "store_listing.orchestration.tasks.fetch_tiktok_trends"
    )
    schedule = beat["tiktok-micro-trends"]["schedule"]
    assert schedule.minute == {10}
    assert schedule.hour == {6}
    assert schedule.day_of_week == {0}


def test_beat_schedule_tiktok_omitted_when_flag_false(redis_url: str) -> None:
    with patch.dict(os.environ, {"REDIS_URL": redis_url, "TIKTOK_ENABLED": "false"}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    assert "tiktok-micro-trends" not in module.celery_app.conf.beat_schedule


def test_beat_schedule_pinterest_runs_twice_weekly(redis_url: str) -> None:
    """Pinterest reduced to 2x/week (Mon+Thu) to cap Apify spend."""
    module = _reload(redis_url)
    schedule = module.celery_app.conf.beat_schedule["pinterest-micro-trends"]["schedule"]
    assert schedule.day_of_week == {0, 3}


def test_beat_schedule_x_runs_twice_weekly(redis_url: str) -> None:
    """X reduced to 2x/week (Tue+Fri) to cap Apify spend."""
    module = _reload(redis_url)
    schedule = module.celery_app.conf.beat_schedule["x-micro-trends"]["schedule"]
    assert schedule.day_of_week == {1, 4}


def test_beat_schedule_reddit_runs_daily(redis_url: str) -> None:
    module = _reload(redis_url)
    schedule = module.celery_app.conf.beat_schedule["reddit-micro-trends"]["schedule"]
    assert schedule.minute == {30}
    assert schedule.hour == {6}


def test_beat_schedule_youtube_runs_daily(redis_url: str) -> None:
    module = _reload(redis_url)
    schedule = module.celery_app.conf.beat_schedule["youtube-micro-trends"]["schedule"]
    assert schedule.minute == {35}
    assert schedule.hour == {6}


def test_beat_schedule_instagram_registered_when_enabled(redis_url: str) -> None:
    with patch.dict(os.environ, {"REDIS_URL": redis_url, "INSTAGRAM_ENABLED": "true"}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    beat = module.celery_app.conf.beat_schedule
    assert (
        beat["instagram-micro-trends"]["task"]
        == "store_listing.orchestration.tasks.fetch_instagram_trends"
    )
    assert beat["instagram-micro-trends"]["schedule"].day_of_week == {5}


def test_beat_schedule_instagram_omitted_when_flag_false(redis_url: str) -> None:
    with patch.dict(os.environ, {"REDIS_URL": redis_url, "INSTAGRAM_ENABLED": "false"}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    assert "instagram-micro-trends" not in module.celery_app.conf.beat_schedule


def test_fetch_reddit_trends_harvests_active_seeds(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="mom humor", promotion_score=0),
    ]
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "RedditClient", return_value=client_mock),
    ):
        result = module.fetch_reddit_trends.run()

    request = client_mock.harvest_and_store.call_args.args[0]
    assert request.seed_keywords == ["mom humor"]
    assert result["status"] == "success"


def test_fetch_youtube_trends_harvests_active_seeds(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="gym fitness", promotion_score=0),
    ]
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "YouTubeClient", return_value=client_mock),
    ):
        result = module.fetch_youtube_trends.run()

    request = client_mock.harvest_and_store.call_args.args[0]
    assert request.seed_keywords == ["gym fitness"]
    assert result["status"] == "success"


class FakeHealthTracker:
    def __init__(self) -> None:
        self.outcomes: list[tuple[str, str, str | None]] = []

    def record(self, source: str, outcome: str, *, error: str | None = None) -> None:
        self.outcomes.append((source, outcome, error))


def _reload_with_health(redis_url: str):
    with patch.dict(os.environ, {"REDIS_URL": redis_url, "SOURCE_HEALTH_ENABLED": "true"}):
        module = importlib.import_module("store_listing.orchestration.tasks")
    return importlib.reload(module)


def test_health_reports_failure_when_harvest_raises(redis_url: str) -> None:
    module = _reload_with_health(redis_url)
    tracker = FakeHealthTracker()
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = []

    with (
        patch("store_listing.orchestration.source_health.build_tracker", return_value=tracker),
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(
            module.GoogleTrendsClient, "harvest_and_store", side_effect=RuntimeError("boom")
        ),
        pytest.raises(RuntimeError),
    ):
        module.fetch_daily_trends.run()

    assert tracker.outcomes[0] == ("google", "failure", "boom")


def test_health_reports_empty_when_no_results(redis_url: str) -> None:
    module = _reload_with_health(redis_url)
    tracker = FakeHealthTracker()
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = []
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([], [])

    with (
        patch("store_listing.orchestration.source_health.build_tracker", return_value=tracker),
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "GoogleTrendsClient", return_value=client_mock),
    ):
        module.fetch_daily_trends.run()

    assert ("google", "empty", None) in tracker.outcomes


def test_health_reports_success_when_results_present(redis_url: str) -> None:
    module = _reload_with_health(redis_url)
    tracker = FakeHealthTracker()
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = []
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch("store_listing.orchestration.source_health.build_tracker", return_value=tracker),
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "GoogleTrendsClient", return_value=client_mock),
    ):
        module.fetch_daily_trends.run()

    assert ("google", "success", None) in tracker.outcomes


def test_health_tracks_tiktok_source_by_tag(redis_url: str) -> None:
    module = _reload_with_health(redis_url)
    tracker = FakeHealthTracker()
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="pickleball", promotion_score=0)
    ]
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([], ["#pickleball"])

    with (
        patch("store_listing.orchestration.source_health.build_tracker", return_value=tracker),
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "TikTokClient", return_value=client_mock),
    ):
        result = module.fetch_tiktok_trends.run()

    assert result["status"] == "failed"
    assert tracker.outcomes[0][0] == "tiktok"
    assert tracker.outcomes[0][1] == "failure"


def test_health_disabled_runs_task_without_tracking(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = []
    client_mock = MagicMock()
    client_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch("store_listing.orchestration.source_health.build_tracker", return_value=None),
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "GoogleTrendsClient", return_value=client_mock),
    ):
        result = module.fetch_daily_trends.run()

    assert result["status"] == "success"


def test_marketplace_health_records_both_sources_on_success(redis_url: str) -> None:
    module = _reload_with_health(redis_url)
    tracker = FakeHealthTracker()
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="mom humor", promotion_score=0),
    ]
    harvester_mock = MagicMock()
    harvester_mock.harvest_and_store.return_value = ([object()], [])

    with (
        patch("store_listing.orchestration.tasks.build_tracker", return_value=tracker),
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "AutocompleteHarvester", return_value=harvester_mock),
    ):
        module.fetch_marketplace_suggestions.run()

    sources_recorded = {o[0] for o in tracker.outcomes}
    assert "amazon" in sources_recorded
    assert "etsy" in sources_recorded
    assert all(o[1] == "success" for o in tracker.outcomes)


def test_marketplace_health_records_failure_for_source_with_all_seeds_failed(
    redis_url: str,
) -> None:
    module = _reload_with_health(redis_url)
    tracker = FakeHealthTracker()
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="mom humor", promotion_score=0),
    ]
    harvester_mock = MagicMock()
    harvester_mock.harvest_and_store.return_value = ([object()], ["amazon:mom humor"])

    with (
        patch("store_listing.orchestration.tasks.build_tracker", return_value=tracker),
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "AutocompleteHarvester", return_value=harvester_mock),
    ):
        module.fetch_marketplace_suggestions.run()

    outcomes_by_source = {o[0]: o[1] for o in tracker.outcomes}
    assert outcomes_by_source["amazon"] == "failure"
    assert outcomes_by_source["etsy"] == "success"


def test_beat_schedule_seed_injection_runs_daily_0555(redis_url: str) -> None:
    module = _reload(redis_url)
    schedule = module.celery_app.conf.beat_schedule["seed-context-injection"]["schedule"]
    assert schedule.minute == {55}
    assert schedule.hour == {5}


def test_beat_schedule_registers_the_discovery_task(redis_url: str) -> None:
    module = _reload(redis_url)
    beat = module.celery_app.conf.beat_schedule
    assert (
        beat["trend-discovery"]["task"]
        == "store_listing.orchestration.tasks.fetch_discovery_trends"
    )


def test_the_discovery_seeds_are_not_used_to_harvest(redis_url: str) -> None:
    # A discovery was found without a seed, so expanding it again is the pool
    # talking to itself (issue #201).
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="cat lover mug", promotion_score=0, origin="trend"),
        ActiveSeed(id=2, query="national dog day", promotion_score=10, origin="discovery"),
    ]

    keywords = module._active_seed_keywords(db_mock)

    assert keywords == ["cat lover mug"]


def test_harvest_skips_expired_and_out_of_season_seeds(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    db_mock.list_active_seeds.return_value = [
        ActiveSeed(id=1, query="cat lover mug", promotion_score=0, origin="trend"),
        ActiveSeed(
            id=2,
            query="halloween mug",
            promotion_score=4000,
            origin="calendar",
            theme="halloween",
            seasonal_window_end=date(2026, 10, 31),
        ),
        ActiveSeed(id=3, query="halloween coffee", promotion_score=2000, origin="trend"),
    ]
    db_mock.list_top_guiding_trends.return_value = []

    keywords = module._active_seed_keywords(db_mock)

    assert keywords == ["cat lover mug"]


def test_the_discovery_task_asks_for_a_rotating_window_of_categories(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()
    harvester = MagicMock()
    harvester.harvest_and_store.return_value = ([], [])

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch("store_listing.ingest.trends.discovery.DiscoveryHarvester", return_value=harvester),
    ):
        result = module.fetch_discovery_trends.run()

    assert result["status"] == "success"
    assert result["categories"]
    request = harvester.harvest_and_store.call_args.args[0]
    assert request.categories == tuple(result["categories"])


def test_beat_schedule_llm_curation_registered_when_enabled(redis_url: str) -> None:
    with patch.dict(os.environ, {"REDIS_URL": redis_url, "LLM_SEED_CURATION_ENABLED": "true"}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    beat = module.celery_app.conf.beat_schedule
    assert (
        beat["llm-seed-curation"]["task"] == "store_listing.orchestration.tasks.curate_seeds_task"
    )
    schedule = beat["llm-seed-curation"]["schedule"]
    assert schedule.minute == {50}
    assert schedule.hour == {2, 6, 10, 14, 18, 22}


def test_curation_schedule_from_env(redis_url: str) -> None:
    with patch.dict(
        os.environ,
        {
            "REDIS_URL": redis_url,
            "LLM_SEED_CURATION_ENABLED": "true",
            "LLM_CURATION_SCHEDULE": "0 */3 * * *",
        },
    ):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    schedule = module.celery_app.conf.beat_schedule["llm-seed-curation"]["schedule"]
    assert schedule.minute == {0}
    assert schedule.hour == {0, 3, 6, 9, 12, 15, 18, 21}


def test_briefs_schedule_from_env(redis_url: str) -> None:
    with patch.dict(
        os.environ,
        {
            "REDIS_URL": redis_url,
            "LLM_DESIGN_BRIEFS_ENABLED": "true",
            "LLM_BRIEFS_SCHEDULE": "30 8 * * *",
        },
    ):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    schedule = module.celery_app.conf.beat_schedule["llm-design-briefs"]["schedule"]
    assert schedule.minute == {30}
    assert schedule.hour == {8}


def test_image_gen_schedule_from_env(redis_url: str) -> None:
    with patch.dict(
        os.environ,
        {
            "REDIS_URL": redis_url,
            "LLM_DESIGN_BRIEFS_ENABLED": "true",
            "LLM_IMAGE_GEN_SCHEDULE": "0 9 * * *",
        },
    ):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)

    schedule = module.celery_app.conf.beat_schedule["design-image-generation"]["schedule"]
    assert schedule.minute == {0}
    assert schedule.hour == {9}


def test_beat_schedule_llm_curation_omitted_by_default(redis_url: str) -> None:
    module = _reload(redis_url)
    assert "llm-seed-curation" not in module.celery_app.conf.beat_schedule


def test_curate_seeds_task_skips_without_api_key(redis_url: str) -> None:
    module = _reload(redis_url)

    with patch.dict(os.environ, {"LLM_API_KEY": ""}):
        result = module.curate_seeds_task.run()

    assert result["status"] == "skipped"


def test_inject_context_seeds_task_calls_injector(redis_url: str) -> None:
    module = _reload(redis_url)
    db_mock = MagicMock()

    with (
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch(
            "store_listing.orchestration.context_seeds.inject_context_seeds",
            return_value={"status": "success", "injected": 3, "events": ["halloween"]},
        ) as mock_inject,
    ):
        result = module.inject_context_seeds_task.run()

    assert result["status"] == "success"
    mock_inject.assert_called_once_with(db_mock)


def test_worker_start_queues_the_guiding_trend_rebuild(redis_url: str) -> None:
    module = _reload(redis_url)
    with (
        patch.object(module.backfill_guiding_trends_task, "delay") as delay,
        patch.object(module.rescore_seed_pool_task, "delay"),
    ):
        worker_ready.send(sender=None)

    delay.assert_called_once_with()


def test_worker_start_queues_the_seed_pool_rescore(redis_url: str) -> None:
    module = _reload(redis_url)
    with (
        patch.object(module.backfill_guiding_trends_task, "delay"),
        patch.object(module.rescore_seed_pool_task, "delay") as delay,
    ):
        worker_ready.send(sender=None)

    delay.assert_called_once_with()


def test_guiding_trend_rebuild_can_be_forced(redis_url: str) -> None:
    module = _reload(redis_url)
    with (
        patch.object(module, "DatabaseClient"),
        patch.object(module, "ensure_guiding_trends_backfilled", return_value=None),
        patch.object(module, "backfill_guiding_trends", return_value={"status": "rebuilt"}),
    ):
        assert module.backfill_guiding_trends_task.run()["skipped"] is True
        assert module.backfill_guiding_trends_task.run(force=True) == {"status": "rebuilt"}
