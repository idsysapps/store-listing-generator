"""Read-only report of retrieved trend context and paired brief batches.

    python -m store_listing.orchestration.trend_context_report

The report never writes briefs. It prints the phrases retrieved for current
seeds and, when an LLM is configured, generates paired batches with and
without that context so the wording can be compared offline (issue #419).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from typing import Any

from store_listing.orchestration.design_briefs import BriefableCandidate, build_brief_prompt
from store_listing.orchestration.trend_context import TrendHit, retrieve_trend_context
from store_listing.orchestration.trend_index import (
    Embedder,
    FakeTrendIndex,
    TrendIndex,
    TrendIndexStore,
    collect_brief_points,
    collect_trend_points,
    sync_trend_index,
)

logger = logging.getLogger(__name__)

Printer = Callable[[str], None]


def labeled_hit(hit: TrendHit) -> dict[str, str]:
    """One retrieved hit as demand-evidence notes for the eval prompt."""
    return {
        "audience": hit.audience_note,
        "scene": hit.scene_note,
        "heat": hit.heat_level,
        "season": hit.season or "evergreen",
    }


def render_context(seed_query: str, hits: Sequence[TrendHit]) -> str:
    if not hits:
        return f"{seed_query}: (no related phrases)"
    parts = [
        (
            f"{hit.audience_note} / {hit.scene_note} "
            f"[heat={hit.heat_level}; season={hit.season or 'evergreen'}]"
        )
        for hit in hits
    ]
    return f"{seed_query}: " + "; ".join(parts)


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def copies_listing_title(brief_text: str, listing_titles: Sequence[str]) -> bool:
    """Whether the brief repeats a long run of words from a listing title."""
    brief_words = _normalize_words(brief_text)
    if len(brief_words) < 4:
        return False
    brief_joined = " ".join(brief_words)
    for title in listing_titles:
        title_words = _normalize_words(title)
        if len(title_words) < 4:
            continue
        for start in range(len(title_words) - 3):
            gram = " ".join(title_words[start : start + 4])
            if gram in brief_joined:
                return True
    return False


def paired_eval_prompts(
    *,
    seed_query: str,
    related: Sequence[TrendHit],
    today: date,
    avoid_concepts: Sequence[str] = (),
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Eval-only prompts. Production brief generation is left unchanged."""
    seed = BriefableCandidate(
        active_seed_id=1,
        query=seed_query,
        source="eval",
        query_type="search",
        score=0,
        delta=0,
        promotion_score=0,
        product_tags=["dtf_apparel"],
    )
    without_context = build_brief_prompt([seed], [], today, recent_concepts=list(avoid_concepts))
    with_payload = json.loads(without_context[1]["content"])
    with_payload["related_trends"] = [labeled_hit(hit) for hit in related]
    system = (
        without_context[0]["content"]
        + "\nRELATED TRENDS: audience and scene notes are demand evidence only. "
        "Do not copy their wording onto the shirt. Past briefs in "
        "concepts_to_avoid are scenes to avoid, not wording to reuse."
    )
    with_context = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(with_payload, indent=2)},
    ]
    return without_context, with_context


def _populate_memory_index(
    store: TrendIndexStore,
    embedder: Embedder,
    index: TrendIndex,
    now: datetime,
) -> None:
    sync_trend_index(store, embedder, index, now=now)


def run_report(
    store: Any,
    *,
    embedder: Embedder,
    index: TrendIndex,
    llm_completions: Any,
    model: str,
    generate: bool,
    now: datetime | None = None,
    printer: Printer | None = None,
) -> dict[str, Any]:
    """Print retrieved context and optional paired batches. Never writes."""
    moment = now or datetime.now(tz=UTC)
    emit = printer or print
    _populate_memory_index(store, embedder, index, moment)
    seeds = list(store.list_briefable_seeds() or [])
    listing_titles = [
        row.query
        for row in store.list_promoted_candidates_for_index()
        if getattr(row, "source", "") == "etsy"
    ]
    contexts: dict[str, list[TrendHit]] = {}
    for seed in seeds:
        query = str(getattr(seed, "query", "") or "")
        hits = retrieve_trend_context(
            query,
            embedder=embedder,
            index=index,
            now=moment,
            today=moment.date(),
        )
        contexts[query] = hits
        emit(render_context(query, hits))

    generated = {"without_context": [], "with_context": []}
    copied = {"without_context": 0, "with_context": 0}
    if generate and llm_completions is not None and seeds:
        from store_listing.orchestration.design_briefs import _request_briefs

        sample = seeds[:8]
        related = []
        for seed in sample:
            related.extend(contexts.get(str(seed.query), []))
        avoid_concepts = [
            row.concept
            for row in store.list_non_personal_briefs_for_index()
            if getattr(row, "concept", "")
        ][:12]
        without_prompt, with_prompt = paired_eval_prompts(
            seed_query=str(sample[0].query),
            related=related[:2],
            today=moment.date(),
            avoid_concepts=avoid_concepts,
        )
        # Rebuild prompts from the real candidate list so the batch matches
        # production shape, then attach context only on the second call.
        # Past briefs stay concepts to avoid on both sides.
        without_prompt = build_brief_prompt(
            sample, [], moment.date(), recent_concepts=avoid_concepts
        )
        payload = json.loads(without_prompt[1]["content"])
        payload["related_trends_by_seed"] = {
            str(seed.query): [labeled_hit(hit) for hit in contexts.get(str(seed.query), [])]
            for seed in sample
        }
        with_prompt = [
            {
                "role": "system",
                "content": without_prompt[0]["content"]
                + "\nRELATED TRENDS: audience and scene notes are demand evidence "
                "only. Do not copy their wording onto the shirt. Past briefs in "
                "concepts_to_avoid are scenes to avoid, not wording to reuse.",
            },
            {"role": "user", "content": json.dumps(payload, indent=2)},
        ]
        for label, messages in (
            ("without_context", without_prompt),
            ("with_context", with_prompt),
        ):
            briefs, error = _request_briefs(llm_completions, model, messages)
            if error:
                emit(f"{label}: error {error}")
                continue
            for brief in briefs or []:
                text = " ".join(
                    part
                    for part in (brief.concept, brief.headline_text or "", brief.tagline_text or "")
                    if part
                )
                generated[label].append(
                    {
                        "concept": brief.concept,
                        "headline": brief.headline_text,
                    }
                )
                if copies_listing_title(text, listing_titles):
                    copied[label] += 1
                emit(f"{label}: {brief.concept} | {brief.headline_text or ''}")

    return {
        "wrote": False,
        "seeds": len(seeds),
        "generated": generated,
        "copied_listing_titles": copied,
        "indexed_briefs": len(collect_brief_points(store)),
        "indexed_trends": len(collect_trend_points(store, today=moment.date())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generate",
        action="store_true",
        help="also generate paired brief batches; still saves nothing",
    )
    args = parser.parse_args(argv)

    from store_listing.ingest.trends.google_trends import DatabaseClient
    from store_listing.orchestration.trend_index import FakeEmbedder, build_embedder

    store = DatabaseClient()
    try:
        embedder: Embedder = build_embedder()
        embedder.embed(["ping"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Embedding service unavailable, using the local fake embedder: %s", exc)
        embedder = FakeEmbedder()

    index: TrendIndex = FakeTrendIndex(model_name="offline-eval")
    llm = None
    model = ""
    if args.generate:
        from store_listing.orchestration.llm_client import configured, get_llm_client, get_llm_model

        if configured():
            llm = get_llm_client().chat.completions
            model = get_llm_model()
        else:
            print("LLM_API_KEY is not set; paired batches were not generated.")

    result = run_report(
        store,
        embedder=embedder,
        index=index,
        llm_completions=llm,
        model=model,
        generate=args.generate,
    )
    print(
        "SUMMARY: "
        f"seeds={result['seeds']} trends={result['indexed_trends']} "
        f"briefs={result['indexed_briefs']} wrote={result['wrote']}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
