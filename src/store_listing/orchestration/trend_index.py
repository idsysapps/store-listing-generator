"""A derived Qdrant index of curated trends and past briefs.

Postgres stays the source of truth. The index can be rebuilt at any time, so
no schema migration is needed (issue #419).
"""

from __future__ import annotations

import hashlib
import html
import logging
import math
import os
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Final, Protocol

from store_listing.orchestration.guiding_trends import _blocked, _clean, _noisy_phrase
from store_listing.orchestration.holiday_match import holiday_theme_for_query
from store_listing.orchestration.source_heat import guiding_hit_score

logger = logging.getLogger(__name__)

TRENDS_ALIAS: Final[str] = "trends"
BRIEFS_ALIAS: Final[str] = "briefs"
DEFAULT_EMBEDDING_MODEL: Final[str] = "qwen3_embed"
POINT_NAMESPACE: Final[uuid.UUID] = uuid.UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8")
STALE_DAYS: Final[int] = 14

_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(r"\s*(?:,|\|| - | – )\s*")
_BLANK_BRAND_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:comfort colors|bella\s*\+?\s*canvas)\b",
    re.IGNORECASE,
)
_FILLER_WORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "and",
        "design",
        "for",
        "gift",
        "hoodie",
        "idea",
        "kid",
        "men",
        "of",
        "shirt",
        "shirts",
        "sweatshirt",
        "sweatshirts",
        "t-shirt",
        "t-shirts",
        "tee",
        "tees",
        "the",
        "toddler",
        "tshirt",
        "with",
        "women",
    }
)


@dataclass(frozen=True)
class TrendIndexRow:
    """One eligible Postgres row before phrases are merged."""

    query: str
    source: str
    query_type: str
    score: int
    delta: int
    promotion_score: int
    seen_at: datetime
    on_heatmap: bool = False


@dataclass(frozen=True)
class BriefIndexRow:
    """One non-personal brief stored for later duplicate checks."""

    brief_id: int
    concept: str
    headline: str | None
    created_at: datetime
    review_status: str | None


@dataclass(frozen=True)
class TrendPoint:
    """One cleaned trend phrase ready to index."""

    point_id: str
    phrase: str
    embed_text: str
    sources: tuple[str, ...]
    heat: int
    heat_at: datetime
    last_seen: datetime
    season: str | None
    on_heatmap: bool
    evidence_note: str = ""
    audience_note: str = ""
    scene_note: str = ""


@dataclass(frozen=True)
class BriefPoint:
    """One brief ready to index."""

    point_id: str
    brief_id: int
    concept: str
    headline: str | None
    created_at: datetime
    review_status: str | None
    embed_text: str


class TrendIndexStore(Protocol):
    def list_promoted_candidates_for_index(self) -> list[TrendIndexRow]: ...

    def list_active_seeds_for_index(self) -> list[TrendIndexRow]: ...

    def list_live_guiding_trends_for_index(self) -> list[TrendIndexRow]: ...

    def list_non_personal_briefs_for_index(self) -> list[BriefIndexRow]: ...


class Embedder(Protocol):
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class TrendIndex(Protocol):
    model_name: str

    def ensure_ready(self, dimension: int) -> bool: ...

    def alias_target(self, alias: str) -> str | None: ...

    def list_ids(self, alias: str) -> set[str]: ...

    def payload(self, alias: str, point_id: str) -> dict[str, Any] | None: ...

    def upsert_vectors(
        self,
        alias: str,
        points: Sequence[TrendPoint | BriefPoint],
        vectors: Sequence[Sequence[float]],
    ) -> None: ...

    def set_payload(self, alias: str, point_id: str, payload: dict[str, Any]) -> None: ...

    def delete_ids(self, alias: str, point_ids: Sequence[str]) -> None: ...

    def search(
        self,
        alias: str,
        vector: Sequence[float],
        *,
        limit: int,
        now: datetime,
        today: date,
        stale_days: int = STALE_DAYS,
    ) -> list[tuple[TrendPoint, float]]: ...


def qdrant_configured() -> bool:
    return bool(os.environ.get("QDRANT_URL", "").strip())


def embedding_model_name() -> str:
    return os.environ.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL


def physical_collection_name(alias: str, model_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_") or "model"
    return f"{alias}__{slug}"


def point_id_for(phrase: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, phrase))


def _leading_segment(text: str) -> str:
    if len(text) <= 40 and "," not in text and "|" not in text:
        return text
    return _SEGMENT_RE.split(text, maxsplit=1)[0].strip()


def _drop_filler(text: str) -> str:
    words = [word for word in text.split() if word not in _FILLER_WORDS]
    return " ".join(words).strip()


def index_phrase(raw: str) -> str | None:
    """The cleaned phrase stored in the index, or None when it is unusable."""
    unescaped = html.unescape(raw or "")
    cleaned = _clean(_leading_segment(unescaped))
    cleaned = _BLANK_BRAND_RE.sub(" ", cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned or _blocked(cleaned) or _noisy_phrase(cleaned):
        return None
    phrase = _drop_filler(cleaned)
    if not phrase or _blocked(phrase) or _noisy_phrase(phrase):
        return None
    return phrase


def embed_text(raw: str) -> str:
    """The text that is embedded: the cleaned phrase with product filler removed."""
    return index_phrase(raw) or _drop_filler(_clean(html.unescape(raw or "")))


def evidence_note_for(
    *,
    sources: tuple[str, ...],
    heat: int,
    season: str | None,
    on_heatmap: bool,
) -> str:
    """A short note describing where a phrase was seen and how hot it is."""
    source = ", ".join(sources) if sources else "unknown"
    season_label = season or "evergreen"
    note = f"seen on {source}; heat {heat}; {season_label}"
    if on_heatmap:
        note += "; live heatmap"
    return note


def source_label(sources: tuple[str, ...]) -> str:
    return ", ".join(sources)


NOTE_LIMIT: Final[int] = 80


def _safe_topic(phrase: str) -> str | None:
    """The cleaned topic used in stored notes, or None when it is unusable."""
    topic = index_phrase(phrase) or phrase.strip().lower()
    if not topic or _blocked(topic) or _noisy_phrase(topic):
        return None
    return topic


def _clip_note(text: str) -> str:
    clipped = _SPACE_RE.sub(" ", text).strip()
    if len(clipped) <= NOTE_LIMIT:
        return clipped
    return clipped[: NOTE_LIMIT - 1].rstrip() + "…"


def audience_note_for(*, phrase: str, sources: tuple[str, ...]) -> str:
    """A short note about who is looking for this topic."""
    topic = _safe_topic(phrase)
    if topic is None:
        return ""
    source = source_label(sources) or "search"
    return _clip_note(f"{source} shoppers looking for {topic}")


def scene_note_for(*, phrase: str) -> str:
    """A short scene note derived from the cleaned phrase, not a listing title."""
    topic = _safe_topic(phrase)
    if topic is None:
        return ""
    return _clip_note(f"a {topic} scene")


def heat_for_row(row: TrendIndexRow) -> int:
    """Heat on the guiding scale, or the stored promotion score as a fallback."""
    if row.source == "guiding":
        return max(0, row.score)
    heat = guiding_hit_score(row.source, row.query_type, row.score, row.delta)
    if heat > 0:
        return heat
    return max(0, row.promotion_score)


def _aware(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment


def collect_trend_points(store: TrendIndexStore, today: date) -> list[TrendPoint]:
    """Merge promoted candidates, active seeds, and live guiding trends."""
    del today  # Season is tagged from the phrase; eligibility is decided by the store.
    merged: dict[str, dict[str, Any]] = {}
    rows = [
        *store.list_promoted_candidates_for_index(),
        *store.list_active_seeds_for_index(),
        *store.list_live_guiding_trends_for_index(),
    ]
    for row in rows:
        phrase = index_phrase(row.query)
        if phrase is None:
            continue
        heat = heat_for_row(row)
        seen = _aware(row.seen_at)
        current = merged.get(phrase)
        if current is None:
            merged[phrase] = {
                "sources": {row.source},
                "heat": heat,
                "heat_at": seen,
                "last_seen": seen,
                "season": holiday_theme_for_query(row.query) or holiday_theme_for_query(phrase),
                "on_heatmap": row.on_heatmap or row.source == "guiding",
            }
            continue
        current["sources"].add(row.source)
        current["on_heatmap"] = current["on_heatmap"] or row.on_heatmap or row.source == "guiding"
        current["last_seen"] = max(current["last_seen"], seen)
        if heat > current["heat"] or (heat == current["heat"] and seen > current["heat_at"]):
            current["heat"] = heat
            current["heat_at"] = seen
        if current["season"] is None:
            current["season"] = holiday_theme_for_query(row.query) or holiday_theme_for_query(
                phrase
            )
    points = [
        TrendPoint(
            point_id=point_id_for(phrase),
            phrase=phrase,
            embed_text=phrase,
            sources=tuple(sorted(data["sources"])),
            heat=int(data["heat"]),
            heat_at=data["heat_at"],
            last_seen=data["last_seen"],
            season=data["season"],
            on_heatmap=bool(data["on_heatmap"]),
            evidence_note=evidence_note_for(
                sources=tuple(sorted(data["sources"])),
                heat=int(data["heat"]),
                season=data["season"],
                on_heatmap=bool(data["on_heatmap"]),
            ),
            audience_note=audience_note_for(
                phrase=phrase,
                sources=tuple(sorted(data["sources"])),
            ),
            scene_note=scene_note_for(phrase=phrase),
        )
        for phrase, data in merged.items()
        if audience_note_for(phrase=phrase, sources=tuple(sorted(data["sources"])))
        and scene_note_for(phrase=phrase)
    ]
    points.sort(key=lambda point: point.phrase)
    return points


def collect_brief_points(store: TrendIndexStore) -> list[BriefPoint]:
    points: list[BriefPoint] = []
    for row in store.list_non_personal_briefs_for_index():
        text = embed_text(" ".join(part for part in (row.concept, row.headline or "") if part))
        if not text:
            continue
        points.append(
            BriefPoint(
                point_id=point_id_for(f"brief:{row.brief_id}"),
                brief_id=row.brief_id,
                concept=row.concept,
                headline=row.headline,
                created_at=_aware(row.created_at),
                review_status=row.review_status,
                embed_text=text,
            )
        )
    return points


def trend_payload(point: TrendPoint) -> dict[str, Any]:
    return {
        "phrase": point.phrase,
        "source": source_label(point.sources),
        "sources": list(point.sources),
        "heat": point.heat,
        "heat_at": point.heat_at.isoformat(),
        "last_seen": point.last_seen.isoformat(),
        "last_seen_ts": int(point.last_seen.timestamp()),
        "season": point.season or "",
        "on_heatmap": point.on_heatmap,
        "evidence_note": point.evidence_note
        or evidence_note_for(
            sources=point.sources,
            heat=point.heat,
            season=point.season,
            on_heatmap=point.on_heatmap,
        ),
        "audience_note": point.audience_note
        or audience_note_for(phrase=point.phrase, sources=point.sources),
        "scene_note": point.scene_note or scene_note_for(phrase=point.phrase),
        "embed_text": point.embed_text,
        "kind": "trend",
    }


def brief_payload(point: BriefPoint) -> dict[str, Any]:
    return {
        "brief_id": point.brief_id,
        "concept": point.concept,
        "headline": point.headline or "",
        "created_at": point.created_at.isoformat(),
        "review_status": point.review_status or "",
        "embed_text": point.embed_text,
        "kind": "brief",
    }


def _payload_for(point: TrendPoint | BriefPoint) -> dict[str, Any]:
    if isinstance(point, TrendPoint):
        return trend_payload(point)
    payload = brief_payload(point)
    payload["point_id"] = point.point_id
    return payload


class FakeEmbedder:
    """A deterministic embedder for unit tests."""

    dimension = 32

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            self.calls += 1
            vectors.append(_hash_vector(text, self.dimension))
        return vectors


def _hash_vector(text: str, dimension: int) -> list[float]:
    weights = [0.0] * dimension
    words = [word.removesuffix("s") for word in re.findall(r"[a-z0-9]+", text.lower())]
    for word in words or ["empty"]:
        digest = hashlib.sha256(word.encode()).digest()
        for index in range(dimension):
            weights[index] += ((digest[index] / 255.0) * 2.0) - 1.0
        # Shared stems dominate, so "funny cat" stays near "funny kitten"
        # only when they share tokens. Keep a small character signal too.
        for offset in range(max(0, len(word) - 2)):
            gram = word[offset : offset + 3]
            gram_digest = hashlib.sha256(gram.encode()).digest()
            slot = gram_digest[0] % dimension
            weights[slot] += 0.15
    norm = math.sqrt(sum(value * value for value in weights)) or 1.0
    return [value / norm for value in weights]


class OpenAIEmbedder:
    """Embed phrases through the OpenAI-compatible DGX route."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        dimension: int = 1024,
    ) -> None:
        from openai import OpenAI

        self.model = model or embedding_model_name()
        self.dimension = dimension
        self._client = OpenAI(
            base_url=base_url
            or os.environ.get("EMBEDDING_BASE_URL")
            or os.environ.get("LLM_BASE_URL")
            or "http://localhost:9000/v1",
            api_key=api_key or os.environ.get("LLM_API_KEY") or "EMPTY",
            max_retries=0,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(model=self.model, input=list(texts))
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors = [list(item.embedding) for item in ordered]
        if vectors:
            self.dimension = len(vectors[0])
        return vectors


@dataclass
class FakeTrendIndex:
    """In-memory stand-in for Qdrant."""

    model_name: str = DEFAULT_EMBEDDING_MODEL
    _aliases: dict[str, str] = field(default_factory=dict)
    _collections: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = field(
        default_factory=dict
    )

    def ensure_ready(self, dimension: int) -> bool:
        del dimension
        rebuilt = False
        for alias in (TRENDS_ALIAS, BRIEFS_ALIAS):
            target = physical_collection_name(alias, self.model_name)
            current = self._aliases.get(alias)
            if current != target:
                rebuilt = rebuilt or current is not None
                self._collections.setdefault(target, {})
                self._aliases[alias] = target
        return rebuilt

    def alias_target(self, alias: str) -> str | None:
        return self._aliases.get(alias)

    def _bucket(self, alias: str) -> dict[str, tuple[list[float], dict[str, Any]]]:
        target = self._aliases.get(alias) or alias
        return self._collections.setdefault(target, {})

    def list_ids(self, alias: str) -> set[str]:
        return set(self._bucket(alias))

    def payload(self, alias: str, point_id: str) -> dict[str, Any] | None:
        stored = self._bucket(alias).get(point_id)
        return None if stored is None else dict(stored[1])

    def upsert_vectors(
        self,
        alias: str,
        points: Sequence[TrendPoint | BriefPoint],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        bucket = self._bucket(alias)
        for point, vector in zip(points, vectors, strict=True):
            bucket[point.point_id] = (list(vector), _payload_for(point))

    def set_payload(self, alias: str, point_id: str, payload: dict[str, Any]) -> None:
        bucket = self._bucket(alias)
        stored = bucket.get(point_id)
        if stored is None:
            return
        bucket[point_id] = (stored[0], dict(payload))

    def delete_ids(self, alias: str, point_ids: Sequence[str]) -> None:
        bucket = self._bucket(alias)
        for point_id in point_ids:
            bucket.pop(point_id, None)

    def search(
        self,
        alias: str,
        vector: Sequence[float],
        *,
        limit: int,
        now: datetime,
        today: date,
        stale_days: int = STALE_DAYS,
    ) -> list[tuple[TrendPoint, float]]:
        from store_listing.orchestration.trend_context import point_is_eligible

        hits: list[tuple[TrendPoint, float]] = []
        for point_id, (stored_vector, payload) in self._bucket(alias).items():
            point = trend_point_from_payload(point_id, payload)
            if not point_is_eligible(point, now=now, today=today, stale_days=stale_days):
                continue
            hits.append((point, _cosine(vector, stored_vector)))
        hits.sort(key=lambda item: item[1], reverse=True)
        return hits[:limit]


def trend_point_from_payload(point_id: str, payload: dict[str, Any]) -> TrendPoint:
    last_seen = datetime.fromisoformat(str(payload["last_seen"]))
    heat_at = datetime.fromisoformat(str(payload.get("heat_at") or payload["last_seen"]))
    season = payload.get("season") or None
    if season == "":
        season = None
    sources = tuple(str(item) for item in payload.get("sources") or ())
    if not sources and payload.get("source"):
        sources = tuple(
            part.strip() for part in str(payload.get("source")).split(",") if part.strip()
        )
    heat = int(payload.get("heat") or 0)
    on_heatmap = bool(payload.get("on_heatmap"))
    season_value = None if season is None else str(season)
    note = str(payload.get("evidence_note") or "") or evidence_note_for(
        sources=sources,
        heat=heat,
        season=season_value,
        on_heatmap=on_heatmap,
    )
    return TrendPoint(
        point_id=point_id,
        phrase=str(payload.get("phrase") or ""),
        embed_text=str(payload.get("embed_text") or payload.get("phrase") or ""),
        sources=sources,
        heat=heat,
        heat_at=_aware(heat_at),
        last_seen=_aware(last_seen),
        season=season_value,
        on_heatmap=on_heatmap,
        evidence_note=note,
        audience_note=str(payload.get("audience_note") or "")
        or audience_note_for(phrase=str(payload.get("phrase") or ""), sources=sources),
        scene_note=str(payload.get("scene_note") or "")
        or scene_note_for(phrase=str(payload.get("phrase") or "")),
    )


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left)) or 1.0
    right_norm = math.sqrt(sum(b * b for b in right)) or 1.0
    return dot / (left_norm * right_norm)


class QdrantTrendIndex:
    """Qdrant collections reached through stable aliases."""

    def __init__(self, url: str | None = None, model_name: str | None = None) -> None:
        from qdrant_client import QdrantClient

        self.model_name = model_name or embedding_model_name()
        self._client = QdrantClient(
            url=url or os.environ.get("QDRANT_URL") or "http://localhost:6333"
        )

    def ensure_ready(self, dimension: int) -> bool:
        rebuilt = False
        aliases = {
            alias.alias_name: alias.collection_name for alias in self._client.get_aliases().aliases
        }
        for alias in (TRENDS_ALIAS, BRIEFS_ALIAS):
            target = physical_collection_name(alias, self.model_name)
            current = aliases.get(alias)
            if not self._client.collection_exists(target):
                self._create_collection(target, dimension)
                rebuilt = rebuilt or current is not None
            if current != target:
                self._point_alias(alias, target, current)
                rebuilt = rebuilt or current is not None
        return rebuilt

    def _create_collection(self, name: str, dimension: int) -> None:
        from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

        self._client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )
        self._client.create_payload_index(name, "last_seen_ts", PayloadSchemaType.INTEGER)
        self._client.create_payload_index(name, "season", PayloadSchemaType.KEYWORD)

    def _point_alias(self, alias: str, target: str, current: str | None) -> None:
        from qdrant_client.models import (
            CreateAlias,
            CreateAliasOperation,
            DeleteAlias,
            DeleteAliasOperation,
        )

        operations: list[Any] = []
        if current is not None:
            operations.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)))
        operations.append(
            CreateAliasOperation(create_alias=CreateAlias(collection_name=target, alias_name=alias))
        )
        self._client.update_collection_aliases(change_aliases_operations=operations)

    def alias_target(self, alias: str) -> str | None:
        for item in self._client.get_aliases().aliases:
            if item.alias_name == alias:
                return item.collection_name
        return None

    def list_ids(self, alias: str) -> set[str]:
        ids: set[str] = set()
        offset = None
        while True:
            records, offset = self._client.scroll(
                collection_name=alias,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            ids.update(str(record.id) for record in records)
            if offset is None:
                break
        return ids

    def payload(self, alias: str, point_id: str) -> dict[str, Any] | None:
        records = self._client.retrieve(collection_name=alias, ids=[point_id], with_payload=True)
        if not records:
            return None
        payload = records[0].payload or {}
        return dict(payload)

    def upsert_vectors(
        self,
        alias: str,
        points: Sequence[TrendPoint | BriefPoint],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        from qdrant_client.models import PointStruct

        self._client.upsert(
            collection_name=alias,
            points=[
                PointStruct(id=point.point_id, vector=list(vector), payload=_payload_for(point))
                for point, vector in zip(points, vectors, strict=True)
            ],
        )

    def set_payload(self, alias: str, point_id: str, payload: dict[str, Any]) -> None:
        self._client.set_payload(collection_name=alias, payload=payload, points=[point_id])

    def delete_ids(self, alias: str, point_ids: Sequence[str]) -> None:
        if not point_ids:
            return
        self._client.delete(collection_name=alias, points_selector=list(point_ids))

    def search(
        self,
        alias: str,
        vector: Sequence[float],
        *,
        limit: int,
        now: datetime,
        today: date,
        stale_days: int = STALE_DAYS,
    ) -> list[tuple[TrendPoint, float]]:
        from datetime import timedelta

        from qdrant_client.models import (
            FieldCondition,
            Filter,
            IsEmptyCondition,
            MatchAny,
            PayloadField,
            Range,
        )

        from store_listing.orchestration.context_seeds import get_upcoming_events

        cutoff = int((now - timedelta(days=stale_days)).timestamp())
        in_season = [event["name"] for event in get_upcoming_events(today)]
        season_should: list[Any] = [
            IsEmptyCondition(is_empty=PayloadField(key="season")),
            FieldCondition(key="season", match=MatchAny(any=[""])),
        ]
        if in_season:
            season_should.append(FieldCondition(key="season", match=MatchAny(any=in_season)))
        query_filter = Filter(
            must=[
                FieldCondition(key="last_seen_ts", range=Range(gte=cutoff)),
                Filter(should=season_should),
            ]
        )
        response = self._client.query_points(
            collection_name=alias,
            query=list(vector),
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        hits: list[tuple[TrendPoint, float]] = []
        for item in response.points:
            payload = dict(item.payload or {})
            hits.append((trend_point_from_payload(str(item.id), payload), float(item.score or 0.0)))
        return hits

    def replace_collection(
        self,
        alias: str,
        points: Sequence[TrendPoint],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        self.ensure_ready(len(vectors[0]) if vectors else 1024)
        existing = self.list_ids(alias)
        self.upsert_vectors(alias, points, vectors)
        stale = existing - {point.point_id for point in points}
        self.delete_ids(alias, list(stale))


def _sync_alias(
    *,
    alias: str,
    points: Sequence[TrendPoint | BriefPoint],
    embedder: Embedder,
    index: TrendIndex,
) -> dict[str, int]:
    existing = index.list_ids(alias)
    desired = {point.point_id: point for point in points}
    new_points = [point for point in points if point.point_id not in existing]
    updated = 0
    if new_points:
        vectors = embedder.embed([point.embed_text for point in new_points])
        index.upsert_vectors(alias, new_points, vectors)
    for point in points:
        if point.point_id not in existing:
            continue
        payload = _payload_for(point)
        current = index.payload(alias, point.point_id) or {}
        comparable = {key: current.get(key) for key in payload}
        if comparable != payload:
            index.set_payload(alias, point.point_id, payload)
            updated += 1
    stale = [point_id for point_id in existing if point_id not in desired]
    index.delete_ids(alias, stale)
    return {"embedded": len(new_points), "updated": updated, "deleted": len(stale)}


def sync_trend_index(
    store: TrendIndexStore,
    embedder: Embedder,
    index: TrendIndex,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Bring the derived index in line with Postgres."""
    moment = now or datetime.now(tz=UTC)
    rebuilt = index.ensure_ready(embedder.dimension)
    trends = collect_trend_points(store, today=moment.date())
    briefs = collect_brief_points(store)
    trend_stats = _sync_alias(alias=TRENDS_ALIAS, points=trends, embedder=embedder, index=index)
    brief_stats = _sync_alias(alias=BRIEFS_ALIAS, points=briefs, embedder=embedder, index=index)
    return {
        "status": "success",
        "rebuilt": rebuilt,
        "trends": len(trends),
        "briefs": len(briefs),
        "trends_embedded": trend_stats["embedded"],
        "trends_updated": trend_stats["updated"],
        "trends_deleted": trend_stats["deleted"],
        "briefs_embedded": brief_stats["embedded"],
        "briefs_updated": brief_stats["updated"],
        "briefs_deleted": brief_stats["deleted"],
    }


def build_embedder() -> Embedder:
    return OpenAIEmbedder()


def build_index() -> QdrantTrendIndex:
    return QdrantTrendIndex()
