"""Unit tests for the rule-based calendar seed injector."""

from datetime import date
from unittest.mock import MagicMock

from store_listing.orchestration.context_seeds import (
    EVERGREEN_SEED_RULES,
    FUN_THEMES,
    SEASONAL_SEED_RULES,
    get_evergreen_seeds_to_inject,
    get_seeds_to_inject,
    get_upcoming_events,
    inject_context_seeds,
    inject_seasonal_seeds,
)
from store_listing.orchestration.promotion import CONTEXT_SEED_SCORE, ActiveSeed


class TestGetUpcomingEvents:
    def test_halloween_within_window(self) -> None:
        today = date(2026, 9, 25)
        events = get_upcoming_events(today)
        names = [e["name"] for e in events]
        assert "halloween" in names

    def test_halloween_outside_window(self) -> None:
        today = date(2026, 8, 1)
        events = get_upcoming_events(today)
        names = [e["name"] for e in events]
        assert "halloween" not in names

    def test_christmas_60_day_window(self) -> None:
        today = date(2026, 10, 26)
        events = get_upcoming_events(today)
        names = [e["name"] for e in events]
        assert "christmas" in names

    def test_christmas_too_early(self) -> None:
        today = date(2026, 10, 1)
        events = get_upcoming_events(today)
        names = [e["name"] for e in events]
        assert "christmas" not in names

    def test_valentines_day_wraps_year(self) -> None:
        today = date(2026, 12, 30)
        events = get_upcoming_events(today)
        names = [e["name"] for e in events]
        assert "valentines_day" not in names

    def test_valentines_day_within_window(self) -> None:
        today = date(2026, 1, 20)
        events = get_upcoming_events(today)
        names = [e["name"] for e in events]
        assert "valentines_day" in names

    def test_multiple_overlapping_events(self) -> None:
        today = date(2026, 11, 10)
        events = get_upcoming_events(today)
        names = [e["name"] for e in events]
        assert "christmas" in names

    def test_on_event_day(self) -> None:
        today = date(2026, 10, 31)
        events = get_upcoming_events(today)
        names = [e["name"] for e in events]
        assert "halloween" in names

    def test_days_until_correct(self) -> None:
        today = date(2026, 10, 21)
        events = get_upcoming_events(today)
        halloween = next(e for e in events if e["name"] == "halloween")
        assert halloween["days_until"] == 10

    def test_no_events_on_a_quiet_day(self) -> None:
        today = date(2026, 8, 10)
        events = get_upcoming_events(today)
        assert len(events) == 0

    def test_halloween_opens_75_days_out(self) -> None:
        events = get_upcoming_events(date(2026, 8, 20))
        names = [event["name"] for event in events]
        assert "halloween" in names

    def test_christmas_opens_75_days_out(self) -> None:
        events = get_upcoming_events(date(2026, 10, 15))
        names = [event["name"] for event in events]
        assert "christmas" in names

    def test_easter_2026_is_april_5(self) -> None:
        events = get_upcoming_events(date(2026, 2, 1))
        easter = next(event for event in events if event["name"] == "easter")
        assert easter["event_date"] == "2026-04-05"

    def test_easter_2027_is_march_28(self) -> None:
        events = get_upcoming_events(date(2027, 2, 1))
        easter = next(event for event in events if event["name"] == "easter")
        assert easter["event_date"] == "2027-03-28"

    def test_ash_wednesday_is_forty_six_days_before_easter(self) -> None:
        events = get_upcoming_events(date(2026, 2, 10))
        ash = next(event for event in events if event["name"] == "ash_wednesday")
        assert ash["event_date"] == "2026-02-18"

    def test_thanksgiving_2026_is_the_fourth_thursday(self) -> None:
        events = get_upcoming_events(date(2026, 11, 1))
        thanksgiving = next(event for event in events if event["name"] == "thanksgiving")
        assert thanksgiving["event_date"] == "2026-11-26"

    def test_independence_day_is_in_the_june_window(self) -> None:
        events = get_upcoming_events(date(2026, 6, 20))
        names = [event["name"] for event in events]
        assert "independence_day" in names

    def test_graduation_is_in_the_may_window(self) -> None:
        events = get_upcoming_events(date(2026, 5, 10))
        names = [event["name"] for event in events]
        assert "graduation" in names

    def test_all_saints_is_in_the_october_window(self) -> None:
        events = get_upcoming_events(date(2026, 10, 15))
        names = [event["name"] for event in events]
        assert "all_saints" in names

    def test_guadalupe_is_in_the_november_window(self) -> None:
        events = get_upcoming_events(date(2026, 11, 20))
        names = [event["name"] for event in events]
        assert "guadalupe" in names

    def test_new_years_eve_is_in_the_late_december_window(self) -> None:
        events = get_upcoming_events(date(2026, 12, 28))
        names = [event["name"] for event in events]
        nye = next(event for event in events if event["name"] == "new_years_eve")
        assert "new_years_eve" in names
        assert nye["event_date"] == "2026-12-31"
        assert "new years eve shirt" in nye["seeds"]

    def test_new_years_eve_is_outside_the_early_december_window(self) -> None:
        events = get_upcoming_events(date(2026, 11, 20))
        names = [event["name"] for event in events]
        assert "new_years_eve" not in names

    def test_a_december_day_injects_one_guadalupe_seed_and_a_family_christmas(self) -> None:
        pairs = get_seeds_to_inject(date(2026, 12, 2))
        guadalupe = [seed for seed, event in pairs if event == "guadalupe"]
        christmas = [seed for seed, event in pairs if event == "christmas"]
        family = [seed for seed in christmas if seed in SEASONAL_SEED_RULES["christmas"].seeds]

        assert len(guadalupe) == 1
        assert len(family) == 3
        assert "nativity shirt" not in family
        assert "midnight mass shirt" not in family
        assert sum(seed in {"nativity shirt", "midnight mass shirt"} for seed in christmas) <= 1

    def test_a_liturgical_feast_injects_one_seed(self) -> None:
        all_saints = [
            seed for seed, event in get_seeds_to_inject(date(2026, 10, 15)) if event == "all_saints"
        ]
        ash = [
            seed
            for seed, event in get_seeds_to_inject(date(2026, 2, 10))
            if event == "ash_wednesday"
        ]

        assert len(all_saints) == 1
        assert len(ash) == 1

    def test_easter_keeps_one_liturgical_seed_in_the_rotation(self) -> None:
        seeds = [seed.lower() for seed in SEASONAL_SEED_RULES["easter"].seeds]
        liturgical = [seed for seed in seeds if "risen" in seed or "resurrection" in seed]

        assert liturgical == ["he is risen shirt"]


class TestGetSeedsToInject:
    def test_returns_seed_event_pairs(self) -> None:
        today = date(2026, 9, 25)
        pairs = get_seeds_to_inject(today)
        seeds = [p[0] for p in pairs]
        events = [p[1] for p in pairs]
        assert seeds
        assert set(seeds) <= set(SEASONAL_SEED_RULES["halloween"].seeds)
        assert all(e == "halloween" for e in events)

    def test_only_a_few_seeds_per_event_are_injected(self) -> None:
        # A holiday used to inject its whole seed list every day, which is
        # what made the pool all-Halloween (issue #198).
        today = date(2026, 9, 25)
        pairs = get_seeds_to_inject(today, per_event=2)
        assert len(pairs) == 2

    def test_empty_when_no_events(self) -> None:
        today = date(2026, 8, 10)
        pairs = get_seeds_to_inject(today)
        assert pairs == []


class TestInjectSeasonalSeeds:
    def test_inserts_seeds_and_logs(self) -> None:
        db = MagicMock()
        db.insert_active_seed.return_value = 1
        db.insert_curation_log.return_value = 1

        result = inject_seasonal_seeds(db, today=date(2026, 9, 25), per_event=3)

        assert result["status"] == "success"
        assert result["injected"] == 3
        assert "halloween" in result["events"]
        assert db.insert_active_seed.call_count == 3
        assert db.insert_curation_log.call_count == result["injected"]

    def test_the_seeds_of_an_event_are_injected_over_the_season(self) -> None:
        # Every seed of the event gets its turn, not only the first three.
        db = MagicMock()
        db.insert_active_seed.return_value = 1
        db.insert_curation_log.return_value = 1

        injected: set[str] = set()
        for day in range(16, 31):
            inject_seasonal_seeds(db, today=date(2026, 9, day), per_event=3)
            injected.update(call.kwargs["query"] for call in db.insert_active_seed.call_args_list)
            db.insert_active_seed.reset_mock()

        assert injected == set(SEASONAL_SEED_RULES["halloween"].seeds)

    def test_skips_duplicate_seeds(self) -> None:
        db = MagicMock()
        db.insert_active_seed.return_value = None
        db.insert_curation_log.return_value = 1

        result = inject_seasonal_seeds(db, today=date(2026, 9, 25))

        assert result["injected"] == 0
        assert db.insert_curation_log.call_count == 0

    def test_no_events_returns_zero(self) -> None:
        db = MagicMock()

        result = inject_seasonal_seeds(db, today=date(2026, 8, 10))

        assert result["injected"] == 0
        assert result["events"] == []
        assert not db.insert_active_seed.called

    def test_logs_with_calendar_inject_action(self) -> None:
        db = MagicMock()
        db.insert_active_seed.return_value = 1
        db.insert_curation_log.return_value = 1

        inject_seasonal_seeds(db, today=date(2026, 9, 25))

        log_call = db.insert_curation_log.call_args
        assert log_call.kwargs["action"] == "calendar_inject"
        assert log_call.kwargs["event_context"] == "halloween"
        assert log_call.kwargs["llm_model"] is None

    def test_the_seed_knows_the_event_it_belongs_to(self) -> None:
        db = MagicMock()
        db.insert_active_seed.return_value = 1
        db.insert_curation_log.return_value = 1

        inject_seasonal_seeds(db, today=date(2026, 9, 25))

        kwargs = db.insert_active_seed.call_args.kwargs
        assert kwargs["origin"] == "calendar"
        assert kwargs["theme"] == "halloween"
        assert kwargs["seasonal_window_end"] == date(2026, 10, 31)
        assert kwargs["promotion_score"] == CONTEXT_SEED_SCORE


class TestArchiveExpiredSeeds:
    def test_daily_injection_archives_expired_and_out_of_season_seeds(self) -> None:
        db = MagicMock()
        db.insert_active_seed.return_value = 1
        db.insert_curation_log.return_value = 1
        db.list_active_seeds.return_value = [
            ActiveSeed(
                id=1,
                query="halloween mug",
                promotion_score=4000,
                origin="calendar",
                theme="halloween",
                seasonal_window_end=date(2026, 10, 31),
            ),
            ActiveSeed(id=2, query="halloween coffee", promotion_score=2000, origin="trend"),
            ActiveSeed(id=3, query="cat lover shirt", promotion_score=4000, origin="evergreen"),
        ]

        result = inject_context_seeds(db, today=date(2026, 12, 2))

        archived = {call.args[0] for call in db.archive_active_seed.call_args_list}
        assert "halloween mug" in archived
        assert "halloween coffee" in archived
        assert "cat lover shirt" not in archived
        assert result["archived"] == 2


class TestEvergreenReserve:
    def test_each_day_is_mostly_fun_and_faith_is_occasional(self) -> None:
        identity = {"family", "hobbies", "trades"}
        day = date(2026, 3, 1)
        faith_days = 0
        for _ in range(16):
            themes = {theme for _, theme, _ in get_evergreen_seeds_to_inject(day, per_day=4)}
            assert themes & identity
            assert themes & FUN_THEMES
            assert len(themes & {"faith"}) <= 1
            if "faith" in themes:
                faith_days += 1
            day = date.fromordinal(day.toordinal() + 1)
        assert faith_days == 4

    def test_off_brand_phrases_are_not_seeded(self) -> None:
        seeds = [seed for rule in SEASONAL_SEED_RULES.values() for seed in rule.seeds]
        seeds.extend(seed for rule in EVERGREEN_SEED_RULES.values() for seed in rule.seeds)
        blob = " ".join(seeds)
        for phrase in (
            "hangover",
            "galentine",
            "anti valentine",
            "dad bod",
            "plant mom",
            "witch humor",
            "mental health",
            " mug",
            " sticker",
            " hoodie",
        ):
            assert phrase not in blob

    def test_the_faith_list_is_a_standing_theme(self) -> None:
        assert "faith" in EVERGREEN_SEED_RULES
        assert "catholic mom shirt" in EVERGREEN_SEED_RULES["faith"].seeds
