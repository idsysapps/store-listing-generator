"""Tests for listing-rewrite Redis progress messages."""

from __future__ import annotations

from store_listing.orchestration.listing_rewrite_progress import (
    CHANNEL,
    ListingRewriteStatus,
    listing_rewrite_status,
    publish_status,
    status_key,
)


class _FakeRedis:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []
        self.values: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    def publish(self, channel: str, payload: str) -> None:
        self.messages.append((channel, payload))

    def set(self, key: str, payload: str) -> None:
        self.values[key] = payload

    def expire(self, key: str, ttl: int) -> None:
        self.ttls[key] = ttl


def test_status_json_uses_the_names_the_subscription_reads() -> None:
    status = listing_rewrite_status(
        brief_id=7,
        phase="done",
        listing_description="For coffee lovers on Sunday mornings.",
    )

    restored = ListingRewriteStatus.from_json(status.to_json())

    assert restored.brief_id == 7
    assert restored.phase == "done"
    assert restored.listing_description == "For coffee lovers on Sunday mornings."
    assert restored.channel == CHANNEL


def test_publish_keeps_the_latest_status_for_a_late_subscriber() -> None:
    client = _FakeRedis()
    status = listing_rewrite_status(brief_id=12, phase="rewriting")

    publish_status(client, status)

    assert client.messages == [(CHANNEL, status.to_json())]
    assert client.values[status_key(12)] == status.to_json()
    assert client.ttls[status_key(12)] == 600
