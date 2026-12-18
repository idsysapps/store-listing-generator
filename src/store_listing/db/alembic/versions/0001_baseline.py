"""Baseline schema matching the former DIY ConfigMap migrations.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-03-17

Existing databases that already have this schema (from the old idempotent
migrations.sql) should be stamped to this revision rather than upgraded
through it. See store_listing.db.migrate.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from alembic import op

revision: str = "0001_baseline"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_BASELINE_SQL = Path(__file__).resolve().parents[2] / "sql" / "baseline.sql"


def upgrade() -> None:
    op.execute(_BASELINE_SQL.read_text())


def downgrade() -> None:
    op.execute(
        """
        DROP TABLE IF EXISTS design_brief_sources CASCADE;
        DROP TABLE IF EXISTS design_briefs CASCADE;
        DROP TABLE IF EXISTS seed_product_tags CASCADE;
        DROP TABLE IF EXISTS seed_curation_log CASCADE;
        DROP TABLE IF EXISTS source_health CASCADE;
        DROP TABLE IF EXISTS fabrication_materials CASCADE;
        DROP TABLE IF EXISTS app_settings CASCADE;
        DROP TABLE IF EXISTS active_seeds CASCADE;
        DROP TABLE IF EXISTS seed_candidates CASCADE;
        DROP TABLE IF EXISTS trend_scores CASCADE;
        DROP TABLE IF EXISTS trend_queries CASCADE;
        """
    )
