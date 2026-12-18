"""The migrate entrypoint stamps DIY databases, then upgrades to head."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from store_listing.db.migrate import (
    BASELINE_REVISION,
    stamp_existing_diy_database,
    upgrade_to_head,
)


class TestStampExistingDiyDatabase:
    def test_skips_when_alembic_version_exists(self) -> None:
        engine = MagicMock()
        with patch("store_listing.db.migrate._table_exists", side_effect=[True]):
            assert stamp_existing_diy_database(engine) is False

    def test_skips_when_the_database_is_empty(self) -> None:
        engine = MagicMock()
        with patch(
            "store_listing.db.migrate._table_exists",
            side_effect=[False, False],
        ):
            assert stamp_existing_diy_database(engine) is False

    def test_stamps_baseline_when_tables_exist_without_alembic(self) -> None:
        engine = MagicMock()
        with (
            patch(
                "store_listing.db.migrate._table_exists",
                side_effect=[False, True],
            ),
            patch("store_listing.db.migrate.command.stamp") as stamp,
            patch("store_listing.db.migrate.alembic_config") as cfg,
        ):
            cfg.return_value = MagicMock()
            assert stamp_existing_diy_database(engine) is True
            stamp.assert_called_once_with(cfg.return_value, BASELINE_REVISION)


class TestUpgradeToHead:
    def test_stamps_then_upgrades(self) -> None:
        engine = MagicMock()
        with (
            patch("store_listing.db.migrate.create_engine", return_value=engine),
            patch("store_listing.db.migrate.stamp_existing_diy_database") as stamp,
            patch("store_listing.db.migrate.command.upgrade") as upgrade,
            patch("store_listing.db.migrate.alembic_config") as cfg,
        ):
            cfg.return_value = MagicMock()
            upgrade_to_head()
            stamp.assert_called_once_with(engine)
            upgrade.assert_called_once_with(cfg.return_value, "head")
            engine.dispose.assert_called_once()
