import logging
import os
from collections.abc import Sequence
from typing import Any

from celery import Celery
from celery.schedules import crontab
from celery.signals import worker_ready

from store_listing.ingest.trends import (
    AutocompleteHarvester,
    DatabaseClient,
    GoogleTrendsClient,
    InstagramClient,
    PinterestClient,
    RedditClient,
    TikTokClient,
    TrendHarvestRequest,
    XClient,
    YouTubeClient,
)
from store_listing.ingest.trends.apify_budget import format_all_in, format_budget
from store_listing.orchestration import celery_redis_url
from store_listing.orchestration.guiding_trends import (
    backfill_guiding_trends,
    ensure_guiding_trends_backfilled,
)
from store_listing.orchestration.product_scope import enabled_product_types
from store_listing.orchestration.promotion import (
    ORIGIN_DISCOVERY,
    STARTER_SEEDS,
    compute_promotion_score,
    ensure_seed_pool_rescored,
)
from store_listing.orchestration.source_health import build_tracker, with_source_health

logger = logging.getLogger(__name__)

celery_app = Celery(
    "store_listing",
    broker=celery_redis_url(),
    backend=celery_redis_url(),
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)


def _tiktok_enabled() -> bool:
    return os.environ.get("TIKTOK_ENABLED", "false").lower() in ("1", "true", "yes")


def _instagram_enabled() -> bool:
    return os.environ.get("INSTAGRAM_ENABLED", "false").lower() in ("1", "true", "yes")


def _llm_curation_enabled() -> bool:
    return os.environ.get("LLM_SEED_CURATION_ENABLED", "false").lower() in ("1", "true", "yes")


def _llm_design_briefs_enabled() -> bool:
    return os.environ.get("LLM_DESIGN_BRIEFS_ENABLED", "false").lower() in ("1", "true", "yes")


def _require_tagline_text() -> bool:
    """Whether a missing tagline should reject the image.

    Off by default: diffusion drops the secondary line often, and losing the
    whole design over it costs more than shipping it without the tagline.
    """
    return os.environ.get("REQUIRE_TAGLINE_TEXT", "false").lower() in ("1", "true", "yes")


def _artwork_validation_enabled() -> bool:
    """Whether the artwork gate runs.

    On by default: an image that shows the product instead of the design
    cannot be printed (issue #195).
    """
    return os.environ.get("ARTWORK_VALIDATION_ENABLED", "true").lower() in ("1", "true", "yes")


def _build_artwork_validator() -> Any:
    """The validator that judges the generated artwork, or None when it is off."""
    if not _artwork_validation_enabled():
        return None

    from store_listing.orchestration.artwork_validation import ArtworkValidator
    from store_listing.orchestration.llm_client import get_artwork_vision_model, get_vision_client

    return ArtworkValidator(client=get_vision_client(), model=get_artwork_vision_model())


def _listing_from_image_enabled() -> bool:
    """Whether the buyer description is rewritten from the finished print."""
    return os.environ.get("LISTING_FROM_IMAGE", "true").lower() in ("1", "true", "yes")


def _build_listing_writer() -> Any:
    """The writer that reads the print, or None when that pass is off."""
    if not _listing_from_image_enabled():
        return None

    from store_listing.orchestration.listing_copy import ListingImageWriter
    from store_listing.orchestration.llm_client import get_artwork_vision_model, get_vision_client

    return ListingImageWriter(client=get_vision_client(), model=get_artwork_vision_model())


def _comfyui_steps() -> int:
    """The step count the image model runs with.

    Flux Schnell is distilled for 4 steps, but the count is a setting, so a
    run can be tuned without a code change (issue #210).
    """
    from store_listing.orchestration.comfyui_client import DEFAULT_STEPS

    try:
        return int(os.environ.get("COMFYUI_STEPS", str(DEFAULT_STEPS)))
    except ValueError:
        logger.warning("COMFYUI_STEPS is not a number, using %d", DEFAULT_STEPS)
        return DEFAULT_STEPS


def _comfyui_cfg() -> float:
    """The cfg the image model runs with.

    Flux ignores the negative prompt at cfg 1, so the value matters when the
    model is not the distilled one (issue #210).
    """
    from store_listing.orchestration.comfyui_client import DEFAULT_CFG

    try:
        return float(os.environ.get("COMFYUI_CFG", str(DEFAULT_CFG)))
    except ValueError:
        logger.warning("COMFYUI_CFG is not a number, using %s", DEFAULT_CFG)
        return DEFAULT_CFG


def _check_llm_model(client: Any, model: str) -> str:
    """Log the models the endpoint serves when the configured one is missing.

    The cluster pointed at a model the DGX proxy does not serve, so every
    brief and curation call failed and the logs never said which model was
    missing (issue #194).
    """
    from store_listing.orchestration.llm_client import check_model_available

    message = check_model_available(client, model)
    if message:
        logger.error("The configured LLM model is not served: %s", message)
    return message


def _artwork_text_validation_enabled() -> bool:
    """Whether the lettering gate runs.

    On by default: the image model cannot spell, and the text of the design is
    drawn on the artwork afterwards, so lettering in the artwork is lettering
    that is wrong (issue #208).
    """
    return os.environ.get("ARTWORK_TEXT_VALIDATION_ENABLED", "true").lower() in (
        "1",
        "true",
        "yes",
    )


def _build_artwork_text_validator() -> Any:
    """The validator that looks for lettering in the artwork, or None when it is off."""
    if not _artwork_text_validation_enabled():
        return None

    from store_listing.orchestration.artwork_validation import ArtworkTextValidator
    from store_listing.orchestration.llm_client import get_artwork_vision_model, get_vision_client

    return ArtworkTextValidator(client=get_vision_client(), model=get_artwork_vision_model())


def _build_character_identity_validator() -> Any:
    """Vision check that a personal render shows the named character (issue #394)."""
    if not _artwork_text_validation_enabled():
        return None

    from store_listing.orchestration.artwork_validation import CharacterIdentityValidator
    from store_listing.orchestration.llm_client import get_artwork_vision_model, get_vision_client

    return CharacterIdentityValidator(client=get_vision_client(), model=get_artwork_vision_model())


def _lettering_brief_rewriter() -> Any:
    """Rewrite a lettered scene through the briefs model, then render it again.

    The image task does not know how a brief is written. When the illustration
    still has lettering after its retries, this asks the same model that wrote
    the brief for a scene without signs, labels, badges or other readable
    objects. Without an LLM the brief is left for attention.
    """

    def rewrite(brief_row: dict[str, Any], reason: str) -> str | None:
        from store_listing.orchestration.design_briefs import rewrite_lettered_brief
        from store_listing.orchestration.llm_client import (
            configured,
            get_llm_client,
            get_llm_model,
        )

        brief_id = brief_row.get("id")
        if not configured():
            logger.warning("Brief %s: lettering rewrite skipped, LLM_API_KEY is not set", brief_id)
            return None
        client = get_llm_client()
        model = get_llm_model()
        _check_llm_model(client, model)
        rewritten = rewrite_lettered_brief(client.chat.completions, model, brief_row, reason)
        if rewritten is None or not rewritten.scene_description:
            return None
        return rewritten.scene_description

    return rewrite


def _build_hero_validator() -> Any:
    """The strict OCR gate for Qwen-drawn lettering, or None when the path is off.

    The hero path is the only one where the image model draws the words, so it
    needs the stricter gate: one wrong letter is a wrong design, not an OCR
    wobble (issue #254).
    """
    from store_listing.orchestration.typographic_hero import typographic_hero_enabled

    if not typographic_hero_enabled():
        return None

    from store_listing.orchestration.llm_client import get_vision_client, get_vision_model
    from store_listing.orchestration.text_validation import StrictTextValidator

    return StrictTextValidator(client=get_vision_client(), model=get_vision_model())


celery_app.conf.beat_schedule = {
    "seed-context-injection": {
        "task": "store_listing.orchestration.tasks.inject_context_seeds_task",
        "schedule": crontab(hour=5, minute=55),
    },
    "daily-trend-harvest": {
        "task": "store_listing.orchestration.tasks.fetch_daily_trends",
        "schedule": crontab(hour=6, minute=0),
    },
    "pinterest-micro-trends": {
        "task": "store_listing.orchestration.tasks.fetch_pinterest_trends",
        "schedule": crontab(hour=6, minute=15, day_of_week="0,3"),
    },
    "marketplace-suggestions": {
        "task": "store_listing.orchestration.tasks.fetch_marketplace_suggestions",
        "schedule": crontab(hour=6, minute=20),
    },
    "x-micro-trends": {
        "task": "store_listing.orchestration.tasks.fetch_x_trends",
        "schedule": crontab(hour=6, minute=25, day_of_week="1,4"),
    },
    "reddit-micro-trends": {
        "task": "store_listing.orchestration.tasks.fetch_reddit_trends",
        "schedule": crontab(hour=6, minute=30),
    },
    "youtube-micro-trends": {
        "task": "store_listing.orchestration.tasks.fetch_youtube_trends",
        "schedule": crontab(hour=6, minute=35),
    },
    "trend-discovery": {
        "task": "store_listing.orchestration.tasks.fetch_discovery_trends",
        "schedule": crontab(hour="*/6", minute=45),
    },
    "guiding-trend-backfill": {
        "task": "store_listing.orchestration.tasks.backfill_guiding_trends_task",
        "schedule": crontab(hour=5, minute=50),
    },
}

if _tiktok_enabled():
    # TikTok is disabled by default: the Apify actor bills per returned video and
    # the free tag-page path is TLS-blocked from our egress. Re-enable by setting
    # TIKTOK_ENABLED=true with cost caps (see #86); the harvest runs weekly
    # (Sunday) so spend stays under Apify's $5/month free tier.
    celery_app.conf.beat_schedule["tiktok-micro-trends"] = {
        "task": "store_listing.orchestration.tasks.fetch_tiktok_trends",
        "schedule": crontab(hour=6, minute=10, day_of_week=0),
    }

if _instagram_enabled():
    # Instagram is disabled by default: fully login-walled, Apify required
    # (~$0.40-2.50/1K posts). Re-enable by setting INSTAGRAM_ENABLED=true;
    # the harvest runs weekly (Saturday) to cap Apify spend.
    celery_app.conf.beat_schedule["instagram-micro-trends"] = {
        "task": "store_listing.orchestration.tasks.fetch_instagram_trends",
        "schedule": crontab(hour=6, minute=40, day_of_week=5),
    }

logger.info("%s", format_all_in())


def _parse_cron(env_var: str, default: str) -> crontab:
    """Parse a 5-field cron expression from an env var into a Celery crontab."""
    expr = os.environ.get(env_var, default)
    parts = expr.split()
    if len(parts) != 5:
        parts = default.split()
    return crontab(
        minute=parts[0],
        hour=parts[1],
        day_of_week=parts[4],
        day_of_month=parts[2],
        month_of_year=parts[3],
    )


if _llm_curation_enabled():
    celery_app.conf.beat_schedule["llm-seed-curation"] = {
        "task": "store_listing.orchestration.tasks.curate_seeds_task",
        "schedule": _parse_cron("LLM_CURATION_SCHEDULE", "50 2,6,10,14,18,22 * * *"),
    }

if _llm_design_briefs_enabled():
    celery_app.conf.beat_schedule["llm-design-briefs"] = {
        "task": "store_listing.orchestration.tasks.generate_design_briefs_task",
        "schedule": _parse_cron("LLM_BRIEFS_SCHEDULE", "0 7 * * *"),
    }
    celery_app.conf.beat_schedule["design-image-generation"] = {
        "task": "store_listing.orchestration.tasks.generate_design_images_task",
        "schedule": _parse_cron("LLM_IMAGE_GEN_SCHEDULE", "30 7 * * *"),
    }
    celery_app.conf.beat_schedule["design-brief-reranking"] = {
        "task": "store_listing.orchestration.tasks.rerank_design_briefs_task",
        "schedule": _parse_cron("LLM_RERANK_SCHEDULE", "0 8 * * *"),
    }


def _active_seed_keywords(db_client: DatabaseClient) -> list[str]:
    """The seeds the harvesters expand.

    A discovery is left out: it was found without a seed to start from, so
    expanding it again is the pool talking to itself (issue #201). Live
    guiding trends are added so a still-hot phrase keeps producing related
    social and search results.
    """
    from datetime import UTC, datetime

    _maybe_backfill_guiding_trends(db_client)
    _maybe_rescore_seed_pool(db_client)
    today = datetime.now(tz=UTC).date()
    keywords = [
        seed.query
        for seed in db_client.list_active_seeds()
        if seed.origin != ORIGIN_DISCOVERY and not seed.is_unavailable(today)
    ]
    loader = getattr(db_client, "list_top_guiding_trends", None)
    try:
        raw = loader() if callable(loader) else []
    except Exception as exc:  # noqa: BLE001
        logger.warning("Guiding trends skipped for this harvest: %s", exc)
        raw = []
    if isinstance(raw, list):
        for trend in raw:
            query = trend.get("query") if isinstance(trend, dict) else None
            if isinstance(query, str) and query and query not in keywords:
                keywords.append(query)
    return keywords


def _maybe_backfill_guiding_trends(db_client: DatabaseClient) -> None:
    """Fill an empty guiding list from harvest rows already stored."""
    try:
        ensure_guiding_trends_backfilled(db_client)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Guiding-trend backfill skipped: %s", exc)


def _maybe_rescore_seed_pool(db_client: DatabaseClient) -> None:
    """Rewrite stored seed scores once after the promotion scales change."""
    rescore = getattr(db_client, "seed_pool_scoring_version", None)
    if not callable(rescore):
        return
    try:
        ensure_seed_pool_rescored(db_client)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Seed-pool rescore skipped: %s", exc)


def _decay_guiding_trends(db_client: DatabaseClient) -> None:
    decay = getattr(db_client, "decay_and_retire_guiding_trends", None)
    if not callable(decay):
        return
    try:
        decay()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Guiding-trend decay skipped: %s", exc)


def _harvest_status(results_count: int, failed_seeds: list[str], seeds: list[str]) -> dict:
    return {
        "status": "failed"
        if len(failed_seeds) == len(seeds)
        else ("partial" if failed_seeds else "success"),
        "results_count": results_count,
        "failed_seeds": failed_seeds,
        "seeds": seeds,
    }


def _bulk_status(results_count: int, failed_targets: list[str], seeds: list[str]) -> dict:
    """Status for harvesters that expand each seed into many targets (tiktok/pinterest/etc)."""
    if results_count == 0 and failed_targets:
        status: str = "failed"
    elif failed_targets:
        status = "partial"
    else:
        status = "success"
    return {
        "status": status,
        "results_count": results_count,
        "failed_targets": failed_targets,
        "seeds": seeds,
    }


@celery_app.task
@with_source_health("google")
def fetch_daily_trends() -> dict:
    db_client = DatabaseClient()
    trends_client = GoogleTrendsClient(db_client=db_client)

    request = TrendHarvestRequest(seed_keywords=_active_seed_keywords(db_client) or STARTER_SEEDS)
    results, failed_seeds = trends_client.harvest_and_store(request)
    _decay_guiding_trends(db_client)

    return _harvest_status(len(results), failed_seeds, request.seed_keywords)


@celery_app.task
@with_source_health("google")
def fetch_trends_manual(seeds: list[str] | None = None) -> dict:
    db_client = DatabaseClient()
    trends_client = GoogleTrendsClient(db_client=db_client)

    request = TrendHarvestRequest(seed_keywords=seeds or ["funny t-shirt", "hoodie", "gift"])
    results, failed_seeds = trends_client.harvest_and_store(request)
    _decay_guiding_trends(db_client)

    return _harvest_status(len(results), failed_seeds, request.seed_keywords)


@celery_app.task
@with_source_health("tiktok")
def fetch_tiktok_trends() -> dict:
    """Harvest TikTok hashtag/sound micro-trends from the active seed set."""
    logger.info("%s", format_budget("tiktok"))
    db_client = DatabaseClient()
    request = TrendHarvestRequest(seed_keywords=_active_seed_keywords(db_client) or STARTER_SEEDS)
    results, failed = TikTokClient(db_client=db_client).harvest_and_store(request)
    _decay_guiding_trends(db_client)
    return _bulk_status(len(results), failed, request.seed_keywords)


@celery_app.task
@with_source_health("pinterest")
def fetch_pinterest_trends() -> dict:
    """Harvest Pinterest search/board traction from the active seed set."""
    logger.info("%s", format_budget("pinterest"))
    db_client = DatabaseClient()
    request = TrendHarvestRequest(seed_keywords=_active_seed_keywords(db_client) or STARTER_SEEDS)
    results, failed = PinterestClient(db_client=db_client).harvest_and_store(request)
    _decay_guiding_trends(db_client)
    return _bulk_status(len(results), failed, request.seed_keywords)


@celery_app.task
def fetch_marketplace_suggestions() -> dict:
    """Collect Amazon + Etsy search autocomplete queries for the active seed set."""
    db_client = DatabaseClient()
    request = TrendHarvestRequest(seed_keywords=_active_seed_keywords(db_client) or STARTER_SEEDS)
    results, failed_sources = AutocompleteHarvester(db_client=db_client).harvest_and_store(request)
    _decay_guiding_trends(db_client)
    _record_marketplace_health(results, failed_sources, request.seed_keywords)
    return _bulk_status(len(results), failed_sources, request.seed_keywords)


def _record_marketplace_health(
    results: Sequence[object], failed_sources: list[str], seeds: list[str]
) -> None:
    tracker = build_tracker()
    if tracker is None:
        return
    failed_by_source: dict[str, list[str]] = {}
    for entry in failed_sources:
        source, _, seed = entry.partition(":")
        failed_by_source.setdefault(source, []).append(seed)
    for source in ("amazon", "etsy"):
        source_failures = failed_by_source.get(source, [])
        if source_failures and len(source_failures) >= len(seeds):
            tracker.record(source, "failure", error=f"all seeds failed for {source}")
        elif source_failures:
            tracker.record(source, "success")
        else:
            tracker.record(source, "success")


@celery_app.task
@with_source_health("x")
def fetch_x_trends() -> dict:
    """Harvest X hashtag/keyword conversation trends from the active seed set."""
    logger.info("%s", format_budget("x"))
    db_client = DatabaseClient()
    request = TrendHarvestRequest(seed_keywords=_active_seed_keywords(db_client) or STARTER_SEEDS)
    results, failed = XClient(db_client=db_client).harvest_and_store(request)
    _decay_guiding_trends(db_client)
    return _bulk_status(len(results), failed, request.seed_keywords)


@celery_app.task
@with_source_health("reddit")
def fetch_reddit_trends() -> dict:
    """Harvest Reddit post titles and subreddit traction from seeds + POD subs."""
    db_client = DatabaseClient()
    request = TrendHarvestRequest(seed_keywords=_active_seed_keywords(db_client) or STARTER_SEEDS)
    results, failed = RedditClient(db_client=db_client).harvest_and_store(request)
    _decay_guiding_trends(db_client)
    return _bulk_status(len(results), failed, request.seed_keywords)


@celery_app.task
@with_source_health("youtube")
def fetch_youtube_trends() -> dict:
    """Harvest YouTube Shorts titles and tags from the active seed set."""
    db_client = DatabaseClient()
    request = TrendHarvestRequest(seed_keywords=_active_seed_keywords(db_client) or STARTER_SEEDS)
    results, failed = YouTubeClient(db_client=db_client).harvest_and_store(request)
    _decay_guiding_trends(db_client)
    return _bulk_status(len(results), failed, request.seed_keywords)


@celery_app.task
@with_source_health("instagram")
def fetch_instagram_trends() -> dict:
    """Harvest Instagram hashtag engagement from the active seed set."""
    logger.info("%s", format_budget("instagram"))
    db_client = DatabaseClient()
    request = TrendHarvestRequest(seed_keywords=_active_seed_keywords(db_client) or STARTER_SEEDS)
    results, failed = InstagramClient(db_client=db_client).harvest_and_store(request)
    _decay_guiding_trends(db_client)
    return _bulk_status(len(results), failed, request.seed_keywords)


@celery_app.task
def backfill_seeds_from_candidates() -> dict:
    """One-time: pre-populate seed_candidates from existing trend_scores."""
    db_client = DatabaseClient()
    processed = 0
    for (
        source_seed,
        query,
        query_type,
        source,
        score,
        delta,
    ) in db_client.list_historic_rising_top():
        promotion_score = compute_promotion_score(source, query_type, score, delta)
        db_client.upsert_seed_candidate(
            source_seed=source_seed,
            query=query,
            source=source,
            query_type=query_type,
            score=score,
            delta=delta,
            promotion_score=promotion_score,
        )
        processed += 1
    return {"status": "success", "candidates_processed": processed}


@celery_app.task
def inject_context_seeds_task() -> dict:
    """Inject the calendar seeds and the evergreen theme seeds before harvesters run."""
    from store_listing.orchestration.context_seeds import inject_context_seeds

    return inject_context_seeds(DatabaseClient())


@celery_app.task
def fetch_discovery_trends() -> dict:
    """Find trends that do not come from the seed pool (issue #201)."""
    from datetime import UTC, datetime

    from store_listing.ingest.trends.autocomplete import AmazonSuggestionClient
    from store_listing.ingest.trends.discovery import (
        DISCOVERY_CATEGORIES,
        DiscoveryHarvester,
        DiscoveryRequest,
        discovery_categories_per_run,
        rotate_categories,
    )

    today = datetime.now(tz=UTC).date()
    categories = rotate_categories(
        tuple(DISCOVERY_CATEGORIES),
        today.toordinal(),
        discovery_categories_per_run(),
    )
    db_client = DatabaseClient()
    harvester = DiscoveryHarvester(
        db_client=db_client,
        amazon=AmazonSuggestionClient(),
    )
    results, failed = harvester.harvest_and_store(DiscoveryRequest(categories=categories))
    _decay_guiding_trends(db_client)

    return {
        "status": "failed" if failed and not results else ("partial" if failed else "success"),
        "results_count": len(results),
        "failed_sources": failed,
        "categories": list(categories),
    }


@celery_app.task
def backfill_guiding_trends_task(force: bool = False) -> dict:
    """Rebuild guiding trends from harvest history already stored. No live APIs."""
    db_client = DatabaseClient()
    if force:
        return backfill_guiding_trends(db_client)
    rebuilt = ensure_guiding_trends_backfilled(db_client)
    if rebuilt is not None:
        return rebuilt
    db_client.decay_and_retire_guiding_trends()
    return {"status": "success", "skipped": True, "reason": "already populated"}


@celery_app.task
def rescore_seed_pool_task(force: bool = False) -> dict:
    """Rescore pending candidates and active seeds from stored raw values."""
    from store_listing.orchestration.promotion import rescore_seed_pool

    db_client = DatabaseClient()
    if force:
        return rescore_seed_pool(db_client)
    rescored = ensure_seed_pool_rescored(db_client)
    if rescored is not None:
        return rescored
    return {"status": "success", "skipped": True, "reason": "already rescored"}


@worker_ready.connect(weak=False, dispatch_uid="queue-guiding-trend-rebuild")
def queue_guiding_trend_rebuild(**_kwargs: Any) -> None:
    """Bring the guiding list up to date when a new worker starts."""
    backfill_guiding_trends_task.delay()  # type: ignore[attr-defined]


@worker_ready.connect(weak=False, dispatch_uid="queue-seed-pool-rescore")
def queue_seed_pool_rescore(**_kwargs: Any) -> None:
    """Rescore the seed pool when a new worker starts and the scales changed."""
    rescore_seed_pool_task.delay()  # type: ignore[attr-defined]


_CURATION_MAX_CHAIN = int(os.environ.get("LLM_CURATION_MAX_CHAIN", "10"))
_CURATION_CHAIN_DELAY = int(os.environ.get("LLM_CURATION_CHAIN_DELAY", "10"))


def _daily_curation_capacity() -> int:
    """Compute how many candidates the normal schedule can process in 24h."""
    from store_listing.orchestration.seed_curation import MAX_CANDIDATES

    cron_expr = os.environ.get("LLM_CURATION_SCHEDULE", "50 2,6,10,14,18,22 * * *")
    hour_field = cron_expr.split()[1] if len(cron_expr.split()) >= 2 else "*"

    if hour_field == "*":
        runs_per_day = 24
    elif "/" in hour_field:
        step = int(hour_field.split("/")[1])
        runs_per_day = 24 // step
    else:
        runs_per_day = len(hour_field.split(","))

    return runs_per_day * MAX_CANDIDATES


@celery_app.task
def curate_seeds_task(chain_depth: int = 0) -> dict:
    """LLM-driven seed curation with automatic catch-up chaining."""
    from store_listing.orchestration.llm_client import (
        configured,
        get_llm_client,
        get_llm_curation_model,
    )
    from store_listing.orchestration.seed_curation import curate_seeds

    if not configured():
        return {"status": "skipped", "reason": "LLM_API_KEY not set"}

    client = get_llm_client()
    model = get_llm_curation_model()
    _check_llm_model(client, model)
    result = curate_seeds(DatabaseClient(), client.chat.completions, model)
    result["llm_model"] = model
    result["trend_index"] = _sync_trend_index_quietly()

    remaining = result.get("remaining", 0)
    daily_capacity = _daily_curation_capacity()
    should_chain = (
        remaining > daily_capacity
        and chain_depth < _CURATION_MAX_CHAIN
        and result.get("status") == "success"
    )
    if should_chain:
        curate_seeds_task.apply_async(args=[chain_depth + 1], countdown=_CURATION_CHAIN_DELAY)  # type: ignore[attr-defined]
        result["chained"] = True
        result["chain_depth"] = chain_depth

    return result


@celery_app.task
def create_custom_brief_task(
    description: str,
    product_type: str,
    personal_use: bool = False,
    image_model: str | None = None,
    style_preset: str | None = None,
) -> dict:
    """Create a design brief from a user's free-text description, then generate its image."""
    from store_listing.orchestration.custom_brief import create_custom_brief
    from store_listing.orchestration.llm_client import configured, get_llm_client, get_llm_model

    if not configured():
        return {"status": "skipped", "reason": "LLM_API_KEY not set"}

    client = get_llm_client()
    model = get_llm_model()
    _check_llm_model(client, model)
    progress_client = _image_progress()[1]
    result = create_custom_brief(
        DatabaseClient(),
        client.chat.completions,
        model,
        description,
        product_type,
        personal_use=personal_use,
        image_model=image_model,
        style_preset=style_preset,
        enabled=enabled_product_types(DatabaseClient()),
        progress_client=progress_client,
    )
    result["llm_model"] = model

    if result.get("status") == "success" and result.get("brief_id"):
        generate_single_brief_image_task.apply_async(  # type: ignore[attr-defined]
            args=[result["brief_id"]], countdown=5
        )
        result["image_generation"] = "queued"

    return result


def _sync_trend_index_quietly() -> dict:
    """Refresh the derived index. A failure leaves current brief behavior unchanged."""
    try:
        return sync_trend_index_task()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Trend index sync skipped: %s", exc)
        return {"status": "error", "reason": str(exc)}


@celery_app.task
def sync_trend_index_task() -> dict:
    """Rebuild or refresh the derived Qdrant trend index from Postgres."""
    from store_listing.orchestration.trend_index import (
        build_embedder,
        build_index,
        qdrant_configured,
        sync_trend_index,
    )

    if not qdrant_configured():
        return {"status": "skipped", "reason": "QDRANT_URL not set"}
    try:
        return sync_trend_index(DatabaseClient(), build_embedder(), build_index())
    except Exception as exc:  # noqa: BLE001
        logger.warning("Trend index sync failed: %s", exc)
        return {"status": "error", "reason": str(exc)}


@celery_app.task
def generate_design_briefs_task() -> dict:
    """LLM-driven design brief generation from curated trend signals."""
    from store_listing.orchestration.design_briefs import generate_design_briefs
    from store_listing.orchestration.llm_client import configured, get_llm_client, get_llm_model

    if not configured():
        return {"status": "skipped", "reason": "LLM_API_KEY not set"}

    client = get_llm_client()
    model = get_llm_model()
    _check_llm_model(client, model)
    enabled = enabled_product_types(DatabaseClient())
    logger.info("Product types in production: %s", ", ".join(enabled))
    _sync_trend_index_quietly()
    result = generate_design_briefs(
        DatabaseClient(), client.chat.completions, model, enabled=enabled
    )
    result["llm_model"] = model
    result["product_types"] = enabled
    return result


@celery_app.task
def rerank_design_briefs_task() -> dict:
    """Re-evaluate design brief confidence against current trend signals."""
    from store_listing.orchestration.brief_reranking import rerank_briefs
    from store_listing.orchestration.llm_client import (
        configured,
        get_llm_client,
        get_llm_curation_model,
    )

    if not configured():
        return {"status": "skipped", "reason": "LLM_API_KEY not set"}

    client = get_llm_client()
    model = get_llm_curation_model()
    _check_llm_model(client, model)
    result = rerank_briefs(DatabaseClient(), client.chat.completions, model)
    result["llm_model"] = model
    return result


@celery_app.task
def replan_design_briefs_task(batch_id: str, feedback: str | None = None) -> dict:
    """Rewrite the text plans of an existing batch before re-rendering it."""
    from store_listing.orchestration.design_briefs import replan_batch
    from store_listing.orchestration.llm_client import configured, get_llm_client, get_llm_model

    if not configured():
        return {"status": "skipped", "reason": "LLM_API_KEY not set"}

    client = get_llm_client()
    model = get_llm_model()
    _check_llm_model(client, model)
    result = replan_batch(
        client.chat.completions,
        model,
        DatabaseClient(),
        batch_id,
        [feedback] if feedback else None,
    )
    result["llm_model"] = model
    return result


def _image_progress() -> tuple[Any, Any]:
    """The publisher and the Redis client that keeps one brief's clock.

    The client is how the image task continues a clock the brief task started.
    """
    import redis

    from store_listing.orchestration.image_progress import publishing

    client = redis.Redis.from_url(celery_redis_url())
    return publishing(client), client


@celery_app.task
def generate_design_images_task() -> dict:
    """Generate images for design briefs via ComfyUI on the DGX, store in S3, update DB."""
    import boto3

    from store_listing.orchestration.comfyui_client import ComfyUIClient
    from store_listing.orchestration.image_pipeline import generate_images_for_briefs
    from store_listing.orchestration.image_storage import S3_BUCKET, S3_ENDPOINT_URL
    from store_listing.orchestration.llm_client import get_vision_client, get_vision_model
    from store_listing.orchestration.text_validation import TextValidator

    s3_kwargs: dict[str, str] = {}
    if S3_ENDPOINT_URL:
        s3_kwargs["endpoint_url"] = S3_ENDPOINT_URL
    s3_client = boto3.client("s3", **s3_kwargs)

    comfyui_client = ComfyUIClient(
        base_url=os.environ.get("COMFYUI_BASE_URL", "http://localhost:8188"),
        timeout_seconds=float(os.environ.get("COMFYUI_TIMEOUT_SECONDS", "300")),
        poll_interval_seconds=float(os.environ.get("COMFYUI_POLL_INTERVAL_SECONDS", "1.0")),
        unet_name=os.environ.get("COMFYUI_UNET_NAME", "flux1-schnell.safetensors"),
        clip_name1=os.environ.get("COMFYUI_CLIP_NAME1", "t5xxl_fp8_e4m3fn.safetensors"),
        clip_name2=os.environ.get("COMFYUI_CLIP_NAME2", "clip_l.safetensors"),
        vae_name=os.environ.get("COMFYUI_VAE_NAME", "ae.safetensors"),
        bg_model_name=os.environ.get("COMFYUI_BG_MODEL_NAME") or None,
        alpha_black_point=int(os.environ.get("COMFYUI_BG_ALPHA_BLACK", "24")),
        alpha_white_point=int(os.environ.get("COMFYUI_BG_ALPHA_WHITE", "240")),
        alpha_erode_pixels=int(os.environ.get("COMFYUI_BG_ERODE_PIXELS", "1")),
        steps=_comfyui_steps(),
        cfg=_comfyui_cfg(),
    )
    text_validator = TextValidator(
        client=get_vision_client(),
        model=get_vision_model(),
        threshold=float(os.environ.get("TEXT_MATCH_THRESHOLD", "0.85")),
        require_tagline=_require_tagline_text(),
    )
    status_publisher, progress_client = _image_progress()

    return generate_images_for_briefs(
        db_client=DatabaseClient(),
        comfyui_client=comfyui_client,
        s3_client=s3_client,
        bucket=S3_BUCKET,
        endpoint_url=S3_ENDPOINT_URL,
        text_validator=text_validator,
        artwork_validator=_build_artwork_validator(),
        artwork_text_validator=_build_artwork_text_validator(),
        character_identity_validator=_build_character_identity_validator(),
        hero_validator=_build_hero_validator(),
        product_types=enabled_product_types(DatabaseClient()),
        brief_rewriter=_lettering_brief_rewriter(),
        listing_writer=_build_listing_writer(),
        status_publisher=status_publisher,
        progress_client=progress_client,
    )


@celery_app.task
def regenerate_listing_description_task(brief_id: int, guidance: str = "") -> dict:
    """Rewrite one product-page description from the finished print and brief context."""
    import boto3
    import redis

    from store_listing.orchestration.image_storage import (
        S3_BUCKET,
        S3_ENDPOINT_URL,
        ImageStorageClient,
    )
    from store_listing.orchestration.listing_copy import regenerate_stored_listing
    from store_listing.orchestration.listing_rewrite_progress import (
        listing_rewrite_status,
        publishing,
    )
    from store_listing.orchestration.llm_client import configured, get_llm_client, get_llm_model

    progress = publishing(redis.Redis.from_url(celery_redis_url()))
    progress(listing_rewrite_status(brief_id=brief_id, phase="rewriting"))

    s3_kwargs: dict[str, str] = {}
    if S3_ENDPOINT_URL:
        s3_kwargs["endpoint_url"] = S3_ENDPOINT_URL
    storage = ImageStorageClient(
        s3_client=boto3.client("s3", **s3_kwargs),
        bucket=S3_BUCKET,
        endpoint_url=S3_ENDPOINT_URL,
    )
    llm_completions = None
    model = ""
    if configured():
        client = get_llm_client()
        model = get_llm_model()
        _check_llm_model(client, model)
        llm_completions = client.chat.completions

    try:
        result = regenerate_stored_listing(
            DatabaseClient(),
            brief_id,
            guidance or "",
            listing_writer=_build_listing_writer(),
            storage=storage,
            llm_completions=llm_completions,
            model=model,
        )
    except Exception as error:
        logger.exception("Listing rewrite failed for brief %s", brief_id)
        progress(
            listing_rewrite_status(
                brief_id=brief_id,
                phase="failed",
                error=str(error),
            )
        )
        raise

    if model:
        result["llm_model"] = model

    status = str(result.get("status") or "")
    description = result.get("listing_description")
    if status in {"success", "unchanged"} and isinstance(description, str) and description.strip():
        progress(
            listing_rewrite_status(
                brief_id=brief_id,
                phase="done",
                listing_description=description,
            )
        )
    else:
        progress(
            listing_rewrite_status(
                brief_id=brief_id,
                phase="failed",
                error=str(result.get("reason") or status or "listing rewrite failed"),
                listing_description=description if isinstance(description, str) else None,
            )
        )
    return result


@celery_app.task
def generate_single_brief_image_task(brief_id: int) -> dict:
    """Generate image for a single design brief — triggered by requestRegeneration."""
    import boto3

    from store_listing.orchestration.comfyui_client import ComfyUIClient
    from store_listing.orchestration.image_pipeline import generate_image_for_brief
    from store_listing.orchestration.image_storage import S3_BUCKET, S3_ENDPOINT_URL
    from store_listing.orchestration.llm_client import get_vision_client, get_vision_model
    from store_listing.orchestration.text_validation import TextValidator

    s3_kwargs: dict[str, str] = {}
    if S3_ENDPOINT_URL:
        s3_kwargs["endpoint_url"] = S3_ENDPOINT_URL
    s3_client = boto3.client("s3", **s3_kwargs)

    comfyui_client = ComfyUIClient(
        base_url=os.environ.get("COMFYUI_BASE_URL", "http://localhost:8188"),
        timeout_seconds=float(os.environ.get("COMFYUI_TIMEOUT_SECONDS", "300")),
        poll_interval_seconds=float(os.environ.get("COMFYUI_POLL_INTERVAL_SECONDS", "1.0")),
        unet_name=os.environ.get("COMFYUI_UNET_NAME", "flux1-schnell.safetensors"),
        clip_name1=os.environ.get("COMFYUI_CLIP_NAME1", "t5xxl_fp8_e4m3fn.safetensors"),
        clip_name2=os.environ.get("COMFYUI_CLIP_NAME2", "clip_l.safetensors"),
        vae_name=os.environ.get("COMFYUI_VAE_NAME", "ae.safetensors"),
        bg_model_name=os.environ.get("COMFYUI_BG_MODEL_NAME") or None,
        alpha_black_point=int(os.environ.get("COMFYUI_BG_ALPHA_BLACK", "24")),
        alpha_white_point=int(os.environ.get("COMFYUI_BG_ALPHA_WHITE", "240")),
        alpha_erode_pixels=int(os.environ.get("COMFYUI_BG_ERODE_PIXELS", "1")),
        steps=_comfyui_steps(),
        cfg=_comfyui_cfg(),
    )
    text_validator = TextValidator(
        client=get_vision_client(),
        model=get_vision_model(),
        threshold=float(os.environ.get("TEXT_MATCH_THRESHOLD", "0.85")),
        require_tagline=_require_tagline_text(),
    )
    status_publisher, progress_client = _image_progress()

    return generate_image_for_brief(
        brief_id=brief_id,
        db_client=DatabaseClient(),
        comfyui_client=comfyui_client,
        s3_client=s3_client,
        bucket=S3_BUCKET,
        endpoint_url=S3_ENDPOINT_URL,
        text_validator=text_validator,
        artwork_validator=_build_artwork_validator(),
        artwork_text_validator=_build_artwork_text_validator(),
        character_identity_validator=_build_character_identity_validator(),
        hero_validator=_build_hero_validator(),
        brief_rewriter=_lettering_brief_rewriter(),
        listing_writer=_build_listing_writer(),
        status_publisher=status_publisher,
        progress_client=progress_client,
    )
