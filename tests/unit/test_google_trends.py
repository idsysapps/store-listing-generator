import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests
from pytrends.exceptions import ResponseError

from store_listing.ingest.trends.google_trends import (
    DatabaseClient,
    GoogleTrendsClient,
    is_valid_trends_query,
)
from store_listing.ingest.trends.schemas import TrendHarvestRequest, TrendResult


class FakeTrendReq:
    def __init__(self, errors=None) -> None:
        self.errors = list(errors or [])
        self.build_payload_calls = 0
        self.interest_by_region_calls = 0
        self.cookie_fetches = 0
        self.cookies = {}

    def build_payload(self, *args, **kwargs) -> None:
        self.build_payload_calls += 1
        if self.errors:
            raise self.errors.pop(0)

    def interest_by_region(self) -> pd.DataFrame:
        self.interest_by_region_calls += 1
        return pd.DataFrame({"funny t-shirt": [45]}, index=["US"])

    def related_queries(self) -> dict[str, dict[str, pd.DataFrame]]:
        return {}

    def interest_over_time(self) -> pd.DataFrame:
        return pd.DataFrame()

    def GetGoogleCookie(self) -> dict[str, str]:
        self.cookie_fetches += 1
        return self.cookies


def response_404() -> ResponseError:
    class _Resp:
        status_code = 404

    return ResponseError.from_response(_Resp())


class TestGoogleTrendsClient:
    @pytest.fixture
    def mock_db_client(self) -> MagicMock:
        return MagicMock(spec=DatabaseClient)

    @pytest.fixture
    def client(self, mock_db_client: MagicMock) -> GoogleTrendsClient:
        return GoogleTrendsClient(
            db_client=mock_db_client,
            trend_req=FakeTrendReq(),
            consent_max_retries=2,
        )

    def test_fetch_trending_returns_trend_results(self, client: GoogleTrendsClient) -> None:
        mock_region_data = pd.DataFrame(
            {
                "funny t-shirt": [45, 50, 55],
            },
            index=["US", "CA", "UK"],
        )

        with patch.object(client, "_build_payload") as mock_payload:
            mock_payload.return_value = {
                "interest_by_region": mock_region_data,
            }

            results = client.fetch_trending("funny t-shirt")

            assert len(results) > 0
            assert all(isinstance(r, TrendResult) for r in results)

    def test_fetch_trending_handles_empty_data(self, client: GoogleTrendsClient) -> None:
        empty_df = pd.DataFrame()

        with patch.object(client, "_build_payload") as mock_payload:
            mock_payload.return_value = {
                "interest_by_region": empty_df,
            }

            results = client.fetch_trending("nonexistent keyword")
            assert results == []

    def test_calculate_delta_returns_percentage(self, client: GoogleTrendsClient) -> None:
        data = pd.DataFrame(
            {
                "test": [100, 150, 200],
            }
        )

        delta = client._calculate_delta(data, "test")
        assert delta == 33

    def test_calculate_delta_handles_zero_previous(self, client: GoogleTrendsClient) -> None:
        data = pd.DataFrame(
            {
                "test": [0, 50, 100],
            }
        )

        delta = client._calculate_delta(data, "test")
        assert delta == 100

    def test_harvest_and_store_inserts_data(
        self, client: GoogleTrendsClient, mock_db_client: MagicMock
    ) -> None:
        mock_db_client.insert_trend_query.return_value = 1
        mock_db_client.insert_trend_score.return_value = 1

        mock_region_data = pd.DataFrame(
            {
                "hoodie": [30],
            },
            index=["US"],
        )

        with patch.object(client, "_build_payload") as mock_payload:
            mock_payload.return_value = {
                "interest_by_region": mock_region_data,
            }

            request = TrendHarvestRequest(seed_keywords=["hoodie"])
            results, failed_seeds = client.harvest_and_store(request)

            assert len(results) > 0
            assert failed_seeds == []
            mock_db_client.insert_trend_query.assert_called()
            mock_db_client.insert_trend_score.assert_called()


class TestDatabaseClient:
    def test_connect_creates_connection(self) -> None:
        with patch("store_listing.ingest.trends.google_trends.psycopg2.connect") as mock_connect:
            mock_conn = MagicMock()
            mock_connect.return_value = mock_conn

            db_client = DatabaseClient(host="localhost", database="test")
            db_client.connect()

            mock_connect.assert_called_once_with(
                host="localhost",
                port=5432,
                database="test",
                user=None,
                password=None,
            )

    def test_connect_uses_env_when_no_args_passed(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "DATABASE_HOST": "store-listing-store-listing-postgres",
                    "DATABASE_PORT": "5432",
                    "DATABASE_NAME": "store_listing",
                    "DATABASE_USER": "store_listing",
                    "DATABASE_PASSWORD": "store_listing",
                },
            ),
            patch("store_listing.ingest.trends.google_trends.psycopg2.connect") as mock_connect,
        ):
            mock_connect.return_value = MagicMock()

            DatabaseClient().connect()

            mock_connect.assert_called_once_with(
                host="store-listing-store-listing-postgres",
                port=5432,
                database="store_listing",
                user="store_listing",
                password="store_listing",
            )

    def test_explicit_args_override_env(self) -> None:
        with (
            patch.dict(os.environ, {"DATABASE_HOST": "env-host"}),
            patch("store_listing.ingest.trends.google_trends.psycopg2.connect") as mock_connect,
        ):
            mock_connect.return_value = MagicMock()

            DatabaseClient(host="explicit-host").connect()

            mock_connect.assert_called_once_with(
                host="explicit-host",
                port=5432,
                database="store_listing",
                user=None,
                password=None,
            )

    def test_insert_trend_query_returns_id(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = (42,)

        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            db_client = DatabaseClient()
            result = db_client.insert_trend_query("hoodie", "funny hoodie")

            assert result == 42

    def test_insert_trend_score_returns_id(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = (99,)

        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            db_client = DatabaseClient()
            result = db_client.insert_trend_score(query_id=1, score=75, delta=10, region="US")

            assert result == 99

    def test_list_active_materials_matches_any_product_type(self) -> None:
        # A material can serve several product types, so the column holds an
        # array and the filter has to match any of them (issue #186). An
        # equality comparison never matched, because the stored value was the
        # whole array.
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = []
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            DatabaseClient().list_active_materials(product_type="dtf_apparel")

        sql = mock_cursor.execute.call_args[0][0]
        assert "= ANY(product_type)" in sql
        assert mock_cursor.execute.call_args[0][1] == ("dtf_apparel",)

    def test_list_active_materials_returns_the_product_types_of_a_material(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = [
            (
                "bc3001-white",
                "Bella Canvas 3001",
                "Bella Canvas",
                "t-shirt",
                "White",
                ["S", "M", "L"],
                "100% cotton",
                ["substrate", "dtf_apparel"],
                "BC3001-WHT",
                4.5,
                {"print_width_in": 12.0, "print_height_in": 16.0},
            )
        ]
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            materials = DatabaseClient().list_active_materials(product_type="dtf_apparel")

        assert materials[0]["product_type"] == ["substrate", "dtf_apparel"]
        assert materials[0]["attributes"] == {"print_width_in": 12.0, "print_height_in": 16.0}

    def test_list_briefs_without_images_skips_needs_attention(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = []
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            DatabaseClient().list_briefs_without_images(product_types=["dtf_apparel"])

        sql = mock_cursor.execute.call_args[0][0]
        assert "needs_attention" in sql
        assert "preparing" in sql
        assert "batch_id <> 'custom'" in sql

    def test_list_briefs_without_images_skips_a_rejected_design(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = []
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            DatabaseClient().list_briefs_without_images(product_types=["dtf_apparel"])
            DatabaseClient().list_briefs_without_images()

        for call in mock_cursor.execute.call_args_list:
            sql = call[0][0]
            assert "review_status IS NULL OR review_status <> 'rejected'" in sql

    def test_list_briefs_for_reranking_skips_a_rejected_design(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = []
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            DatabaseClient().list_briefs_for_reranking()

        sql = mock_cursor.execute.call_args[0][0]
        assert "review_status IS NULL OR review_status <> 'rejected'" in sql

    def test_update_brief_image_keys_marks_the_image_complete(self) -> None:
        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            DatabaseClient().update_brief_image_keys(42, "raw.png", "transparent.png")

        sql = mock_cursor.execute.call_args[0][0]
        assert "image_status = 'complete'" in sql
        assert "image_error = NULL" in sql

    def test_update_brief_image_status_stores_the_reason(self) -> None:
        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            DatabaseClient().update_brief_image_status(
                42, "needs_attention", "The illustration came back as a product."
            )

        assert mock_cursor.execute.call_args[0][1] == (
            "needs_attention",
            "The illustration came back as a product.",
            42,
        )

    def test_get_listing_brief_returns_the_copy_and_the_print_keys(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = (
            7,
            "Powered by Coffee",
            "dtf_apparel",
            ["t-shirt"],
            "coffee lovers",
            "evergreen caffeine culture",
            "warm",
            "POWERED BY COFFEE",
            None,
            None,
            None,
            None,
            "dictionary",
            "text_only",
            [{"external_id": "shirt", "color": "Dark Heather"}],
            "A Dark Heather t-shirt for coffee lovers.",
            "designs/7_transparent.png",
            "designs/7_raw.png",
        )
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            row = DatabaseClient().get_listing_brief(7)

        assert row is not None
        assert row["specific_products"] == ["t-shirt"]
        assert row["reasoning"] == "evergreen caffeine culture"
        assert row["image_key_transparent"] == "designs/7_transparent.png"
        assert row["image_key_raw"] == "designs/7_raw.png"
        assert row["recommended_materials"][0]["color"] == "Dark Heather"

    def test_update_brief_listing_description_stores_the_new_copy(self) -> None:
        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            DatabaseClient().update_brief_listing_description(7, "For coffee lovers on Sunday.")

        sql = mock_cursor.execute.call_args[0][0]
        assert "listing_description = %s" in sql
        assert "visual_style" not in sql
        assert mock_cursor.execute.call_args[0][1] == ("For coffee lovers on Sunday.", 7)

    def test_update_brief_scene_stores_the_rewritten_scene(self) -> None:
        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            DatabaseClient().update_brief_scene(226, "a skeleton doing yoga on a beach towel")

        sql = mock_cursor.execute.call_args[0][0]
        assert "scene_description = %s" in sql
        assert "image_status = NULL" in sql
        assert "image_error = NULL" in sql
        assert mock_cursor.execute.call_args[0][1] == (
            "a skeleton doing yoga on a beach towel",
            226,
        )

    def test_get_app_setting_returns_the_stored_value(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = ("dtf_apparel",)
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            value = DatabaseClient().get_app_setting("enabled_product_types")

        assert value == "dtf_apparel"

    def test_get_app_setting_returns_none_when_it_was_never_stored(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            value = DatabaseClient().get_app_setting("enabled_product_types")

        assert value is None

    def test_set_app_setting_stores_the_value(self) -> None:
        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(DatabaseClient, "connect", return_value=mock_conn):
            DatabaseClient().set_app_setting("enabled_product_types", "dtf_apparel")

        sql = mock_cursor.execute.call_args[0][0]
        assert "INSERT INTO app_settings" in sql
        assert mock_cursor.execute.call_args[0][1] == ("enabled_product_types", "dtf_apparel")


class TestPytrendsHardening:
    @pytest.fixture
    def mock_db_client(self) -> MagicMock:
        return MagicMock(spec=DatabaseClient)

    def test_constructor_passes_timeout_and_retry_to_pytrends(
        self, mock_db_client: MagicMock
    ) -> None:
        with patch("store_listing.ingest.trends.google_trends.TrendReq") as mock_trend_req:
            GoogleTrendsClient(
                db_client=mock_db_client,
                max_retries=4,
                backoff_factor=3.0,
                request_timeout=(5, 30),
            )

            mock_trend_req.assert_called_once_with(
                hl="en-US",
                tz=360,
                timeout=(5, 30),
                retries=4,
                backoff_factor=3.0,
            )

    def test_404_refreshes_cookies_then_succeeds(self, mock_db_client: MagicMock) -> None:
        fake = FakeTrendReq(errors=[response_404()])
        client = GoogleTrendsClient(
            db_client=mock_db_client,
            trend_req=fake,
            consent_max_retries=2,
        )

        results = client.fetch_trending("funny t-shirt")

        assert len(results) == 1
        assert fake.build_payload_calls == 2
        assert fake.cookie_fetches == 1

    def test_transient_network_error_refreshes_and_retries(self, mock_db_client: MagicMock) -> None:
        fake = FakeTrendReq(errors=[requests.exceptions.ConnectionError("boom")])
        client = GoogleTrendsClient(
            db_client=mock_db_client,
            trend_req=fake,
            consent_max_retries=2,
        )

        results = client.fetch_trending("funny t-shirt")

        assert len(results) == 1
        assert fake.build_payload_calls == 2
        assert fake.cookie_fetches == 1

    def test_repeated_404_exhausts_and_harvest_continues(self, mock_db_client: MagicMock) -> None:
        fake = FakeTrendReq(errors=[response_404(), response_404(), response_404()])
        client = GoogleTrendsClient(
            db_client=mock_db_client,
            trend_req=fake,
            consent_max_retries=2,
        )

        with patch("store_listing.ingest.trends.google_trends.logger.warning") as mock_warning:
            results, failed_seeds = client.harvest_and_store(
                TrendHarvestRequest(seed_keywords=["funny t-shirt"])
            )

        assert results == []
        assert failed_seeds == ["funny t-shirt"]
        assert fake.build_payload_calls == 3
        assert fake.cookie_fetches == 2
        mock_warning.assert_called_once()


class TestSeedQualityFilter:
    def test_short_phrase_is_valid(self) -> None:
        assert is_valid_trends_query("funny t-shirt") is True

    def test_single_word_is_valid(self) -> None:
        assert is_valid_trends_query("hoodie") is True

    def test_youtube_title_too_long(self) -> None:
        assert is_valid_trends_query("5 Amazon Products I Can't Believe are Real!") is False

    def test_hashtag_rejected(self) -> None:
        assert is_valid_trends_query("#shorts trending leggings") is False

    def test_official_video_rejected(self) -> None:
        assert is_valid_trends_query("Hoodie Allen - No Interruption (Official Video)") is False

    def test_url_rejected(self) -> None:
        assert is_valid_trends_query("check out https://example.com") is False

    def test_too_many_words_rejected(self) -> None:
        assert is_valid_trends_query("one two three four five six seven eight") is False

    def test_seven_words_accepted(self) -> None:
        assert is_valid_trends_query("one two three four five six seven") is True

    def test_exactly_at_length_limit(self) -> None:
        seed = "a" * 60
        assert is_valid_trends_query(seed) is True

    def test_over_length_limit(self) -> None:
        seed = "a" * 61
        assert is_valid_trends_query(seed) is False


class TestCircuitBreaker:
    @pytest.fixture
    def mock_db_client(self) -> MagicMock:
        return MagicMock(spec=DatabaseClient)

    def _rate_limit_error(self) -> ResponseError:
        class _Resp:
            status_code = 429
            text = "too many requests"

        return ResponseError.from_response(_Resp())

    def test_circuit_breaker_trips_after_consecutive_429s(self, mock_db_client: MagicMock) -> None:
        errors = [self._rate_limit_error() for _ in range(4)]
        fake = FakeTrendReq(errors=errors)
        client = GoogleTrendsClient(
            db_client=mock_db_client,
            trend_req=fake,
            consent_max_retries=0,
            throttle_seconds=0,
        )

        results, failed = client.harvest_and_store(
            TrendHarvestRequest(seed_keywords=["a", "b", "c", "d", "e"])
        )

        assert results == []
        assert len(failed) == 5
        assert fake.build_payload_calls == 3

    def test_successful_seed_resets_circuit_breaker(self, mock_db_client: MagicMock) -> None:
        errors = [self._rate_limit_error(), self._rate_limit_error()]
        fake = FakeTrendReq(errors=errors)
        client = GoogleTrendsClient(
            db_client=mock_db_client,
            trend_req=fake,
            consent_max_retries=0,
            throttle_seconds=0,
        )
        mock_db_client.insert_trend_query.return_value = 1

        seeds = ["fail1", "fail2", "ok", "fail3", "fail4", "still-runs"]
        _results, failed = client.harvest_and_store(TrendHarvestRequest(seed_keywords=seeds))

        assert "fail1" in failed
        assert "fail2" in failed
        assert fake.build_payload_calls == 6
        assert "still-runs" not in failed

    def test_noisy_seeds_filtered_before_harvest(self, mock_db_client: MagicMock) -> None:
        fake = FakeTrendReq()
        client = GoogleTrendsClient(
            db_client=mock_db_client,
            trend_req=fake,
            consent_max_retries=0,
            throttle_seconds=0,
        )
        mock_db_client.insert_trend_query.return_value = 1

        results, _failed = client.harvest_and_store(
            TrendHarvestRequest(
                seed_keywords=[
                    "funny t-shirt",
                    "5 Amazon Products I Can't Believe are Real!",
                    "Hoodie Allen - No Interruption (Official Video)",
                ]
            )
        )

        assert fake.build_payload_calls == 1
        assert len(results) > 0
