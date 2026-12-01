"""Live status for a listing-description rewrite.

Mirrors image_progress: the worker publishes on a Redis channel and keeps the
latest status so a late GraphQL subscriber still sees the outcome.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

logger = logging.getLogger(__name__)

CHANNEL: Final[str] = "listing-rewrite"
STATUS_TTL_SECONDS: Final[int] = 600


def status_key(brief_id: int) -> str:
    """The Redis key that holds the latest rewrite status for one brief."""
    return f"{CHANNEL}:status:{brief_id}"


@dataclass(frozen=True)
class ListingRewriteStatus:
    """The payload published for the GraphQL subscription."""

    brief_id: int
    phase: str
    listing_description: str | None = None
    error: str | None = None

    @property
    def channel(self) -> str:
        return CHANNEL

    def to_json(self) -> str:
        return json.dumps(
            {
                "briefId": self.brief_id,
                "phase": self.phase,
                "listingDescription": self.listing_description,
                "error": self.error,
            }
        )

    @classmethod
    def from_json(cls, payload: str) -> ListingRewriteStatus:
        value: dict[str, Any] = json.loads(payload)
        description = value.get("listingDescription")
        error = value.get("error")
        return cls(
            brief_id=int(value["briefId"]),
            phase=str(value["phase"]),
            listing_description=str(description) if isinstance(description, str) else None,
            error=str(error) if isinstance(error, str) else None,
        )


def listing_rewrite_status(
    *,
    brief_id: int,
    phase: str,
    listing_description: str | None = None,
    error: str | None = None,
) -> ListingRewriteStatus:
    """One status message for a brief."""
    return ListingRewriteStatus(
        brief_id=brief_id,
        phase=phase,
        listing_description=listing_description,
        error=error,
    )


def publish_status(client: Any, status: ListingRewriteStatus) -> None:
    """Publish one status and keep it for a subscriber that connects late."""
    payload = status.to_json()
    client.publish(CHANNEL, payload)
    setter = getattr(client, "set", None)
    if setter is None:
        return
    try:
        expire = getattr(client, "expire", None)
        setter(status_key(status.brief_id), payload)
        if expire is not None:
            expire(status_key(status.brief_id), STATUS_TTL_SECONDS)
    except Exception:
        logger.warning("Listing rewrite status was not stored", exc_info=True)


def publishing(client: Any) -> Callable[[ListingRewriteStatus], None]:
    """A publisher that keeps the rewrite going when Redis is briefly down."""

    def publish(status: ListingRewriteStatus) -> None:
        try:
            publish_status(client, status)
        except Exception:
            logger.warning("Listing rewrite status was not published", exc_info=True)

    return publish
