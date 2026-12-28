"""Live guiding trends ranked by current social and search heat.

Revision ID: 0002_guiding_trends
Revises: 0001_baseline
Create Date: 2026-12-28
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_guiding_trends"
down_revision: str | None = "0001_baseline"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE guiding_trends (
            id SERIAL PRIMARY KEY,
            query VARCHAR(255) NOT NULL UNIQUE,
            aliases TEXT[] NOT NULL DEFAULT '{}',
            rank_score INTEGER NOT NULL DEFAULT 0,
            first_seen_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            last_seen_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            last_ranked_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            retired_at TIMESTAMP WITH TIME ZONE
        )
        """
    )
    op.execute("CREATE INDEX idx_guiding_trends_rank ON guiding_trends(rank_score DESC)")
    op.execute(
        "CREATE INDEX idx_guiding_trends_live ON guiding_trends(retired_at, rank_score DESC)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS guiding_trends CASCADE")
