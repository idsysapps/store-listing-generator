"""Alembic owns the schema; these tests keep the baseline complete.

The old ConfigMap dual-write of schema.sql + migrations.sql is gone. Fresh
installs apply baseline.sql via revision 0001_baseline. Incremental changes
belong in new Alembic revisions under db/alembic/versions/.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = REPO_ROOT / "src" / "store_listing" / "db" / "sql" / "baseline.sql"
APP_DEPLOYMENT = REPO_ROOT / "helm" / "store-listing" / "templates" / "app" / "deployment.yaml"
MIGRATE_JOB = REPO_ROOT / "helm" / "store-listing" / "templates" / "postgres" / "migration-job.yaml"
CONFIGMAP = REPO_ROOT / "helm" / "store-listing" / "templates" / "configmap.yaml"

SEED_COLUMNS = ("origin", "theme", "seasonal_window_end")


def _baseline() -> str:
    return BASELINE.read_text()


class TestBaselineSchema:
    def test_seed_columns_exist_before_the_starter_insert(self) -> None:
        sql = _baseline()
        insert_at = sql.index("INSERT INTO active_seeds")
        for column in SEED_COLUMNS:
            assert sql.index(column) < insert_at, f"{column} is defined after the insert"

    def test_trend_queries_carry_a_source_column(self) -> None:
        assert "source VARCHAR(20) NOT NULL DEFAULT 'google'" in _baseline()

    def test_trend_scores_region_is_wide_enough(self) -> None:
        assert "region VARCHAR(255)" in _baseline()

    def test_design_briefs_carry_pricing(self) -> None:
        assert "pricing JSONB" in _baseline()

    def test_design_briefs_carry_listing_description(self) -> None:
        assert "listing_description TEXT" in _baseline()

    def test_design_briefs_carry_label_plates(self) -> None:
        assert "label_plates JSONB" in _baseline()

    def test_design_briefs_carry_review_columns(self) -> None:
        sql = _baseline()
        assert "review_status VARCHAR(20)" in sql
        assert "rejection_reason TEXT" in sql
        assert "rejected_at TIMESTAMP WITH TIME ZONE" in sql
        assert "rejection_feedback_reviewed_at TIMESTAMP WITH TIME ZONE" in sql

    def test_design_briefs_carry_image_status(self) -> None:
        assert "image_status VARCHAR(30)" in _baseline()

    def test_guiding_trends_revision_creates_the_live_rank_table(self) -> None:
        revision = (
            REPO_ROOT
            / "src"
            / "store_listing"
            / "db"
            / "alembic"
            / "versions"
            / "0002_guiding_trends.py"
        )
        text = revision.read_text()
        assert "CREATE TABLE guiding_trends" in text
        assert "rank_score" in text
        assert "retired_at" in text

    def test_fabrication_materials_store_product_types_as_an_array(self) -> None:
        start = _baseline().index("CREATE TABLE fabrication_materials (")
        end = _baseline().index(");", start)
        block = _baseline()[start:end]
        assert "product_type TEXT[]" in block
        assert "product_type VARCHAR(50)" not in block


class TestHelmUsesAlembic:
    def test_the_app_waits_for_the_schema_before_it_starts(self) -> None:
        assert "store_listing.db.wait_for_schema" in APP_DEPLOYMENT.read_text()

    def test_the_migrate_job_runs_alembic_via_the_app_image(self) -> None:
        job = MIGRATE_JOB.read_text()
        assert "store_listing.db.migrate" in job
        assert ".Values.app.image" in job
        assert "migrations.sql" not in job

    def test_the_configmap_no_longer_embeds_sql(self) -> None:
        text = CONFIGMAP.read_text()
        assert "schema.sql:" not in text
        assert "migrations.sql:" not in text
