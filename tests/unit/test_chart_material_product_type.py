"""Unit: the material product types are stored as an array.

Cost-book publishes the product types a material can serve as a JSON array
(`["substrate","dtf_apparel"]`). The column was a `VARCHAR(50)` that held the
raw JSON text, so a list of three or more types did not fit and the equality
filter never matched (issue #186).

The Alembic baseline is the schema of a fresh database, so it has to agree
with the column the code reads.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = REPO_ROOT / "src" / "store_listing" / "db" / "sql" / "baseline.sql"
TEST_SCHEMA = (
    REPO_ROOT / "trend-service" / "src" / "test" / "resources" / "db" / "fabrication_materials.sql"
)


def _table_block(sql: str, table: str) -> str:
    """The CREATE TABLE block of one table."""
    start = sql.index(f"CREATE TABLE {table} (")
    end = sql.index(");", start)
    return sql[start:end]


class TestProductTypeColumn:
    def test_the_fresh_schema_stores_the_product_types_as_an_array(self) -> None:
        sql = _table_block(BASELINE.read_text(), "fabrication_materials")

        assert "product_type TEXT[]" in sql
        assert "product_type VARCHAR(50)" not in sql

    def test_the_test_schema_stores_the_product_types_as_an_array(self) -> None:
        sql = TEST_SCHEMA.read_text()

        assert "product_type TEXT[]" in sql
