"""Unit tests for when the trend index sync runs."""

from __future__ import annotations

import importlib
import os
from unittest.mock import MagicMock, patch


def _reload(redis_url: str):
    with patch.dict(os.environ, {"REDIS_URL": redis_url}):
        module = importlib.import_module("store_listing.orchestration.tasks")
        importlib.reload(module)
    return module


def test_curation_syncs_the_trend_index_afterwards() -> None:
    module = _reload("redis://localhost:6379/0")
    db_mock = MagicMock()
    with (
        patch.dict(os.environ, {"LLM_API_KEY": "key"}),
        patch.object(module, "DatabaseClient", return_value=db_mock),
        patch.object(module, "_check_llm_model"),
        patch(
            "store_listing.orchestration.llm_client.get_llm_client",
            return_value=MagicMock(),
        ),
        patch(
            "store_listing.orchestration.llm_client.get_llm_curation_model",
            return_value="model",
        ),
        patch(
            "store_listing.orchestration.seed_curation.curate_seeds",
            return_value={"status": "success", "remaining": 0},
        ),
        patch.object(module, "sync_trend_index_task") as sync_task,
    ):
        sync_task.return_value = {"status": "success"}
        result = module.curate_seeds_task.run()

    assert result["status"] == "success"
    sync_task.assert_called()


def test_brief_generation_syncs_the_index_first() -> None:
    module = _reload("redis://localhost:6379/0")
    order: list[str] = []

    def _sync() -> dict:
        order.append("sync")
        return {"status": "success"}

    def _generate(*_args: object, **_kwargs: object) -> dict:
        order.append("briefs")
        return {"status": "success", "briefs_created": 0}

    with (
        patch.dict(os.environ, {"LLM_API_KEY": "key"}),
        patch.object(module, "DatabaseClient", return_value=MagicMock()),
        patch.object(module, "_check_llm_model"),
        patch(
            "store_listing.orchestration.llm_client.get_llm_client",
            return_value=MagicMock(),
        ),
        patch(
            "store_listing.orchestration.llm_client.get_llm_model",
            return_value="model",
        ),
        patch.object(module, "enabled_product_types", return_value=["dtf_apparel"]),
        patch(
            "store_listing.orchestration.design_briefs.generate_design_briefs",
            side_effect=_generate,
        ),
        patch.object(module, "sync_trend_index_task") as sync_task,
    ):
        sync_task.side_effect = _sync
        module.generate_design_briefs_task.run()

    assert order == ["sync", "briefs"]


def test_sync_task_skips_when_qdrant_is_not_configured() -> None:
    module = _reload("redis://localhost:6379/0")
    with patch.dict(os.environ, {"QDRANT_URL": ""}):
        result = module.sync_trend_index_task()
    assert result["status"] == "skipped"
