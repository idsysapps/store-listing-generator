"""Unit tests for the seed pool balance (issue #198).

The pool is fed by a calendar of holidays and by standing themes. Without a
rule the season takes every slot, so the pool has to keep both.
"""

from datetime import date

from store_listing.orchestration.brief_mix import event_theme_for_query, is_devotion_seed
from store_listing.orchestration.context_seeds import (
    EVERGREEN_SEED_RULES,
    get_evergreen_seeds_to_inject,
    get_seeds_to_inject,
    inject_evergreen_seeds,
    inject_seasonal_seeds,
    rotate_seeds,
)
from store_listing.orchestration.holiday_match import holiday_theme_for_query
from store_listing.orchestration.promotion import (
    CONTEXT_SEED_SCORE,
    ActiveSeed,
    enforce_cap,
    select_briefable_seeds,
)


def _seed(
    seed_id: int,
    query: str,
    score: int = 100,
    origin: str = "trend",
    theme: str | None = None,
    window_end: date | None = None,
) -> ActiveSeed:
    return ActiveSeed(
        id=seed_id,
        query=query,
        promotion_score=score,
        origin=origin,
        theme=theme,
        seasonal_window_end=window_end,
    )


class TestCalendarInjection:
    def test_only_a_few_seeds_per_event_are_injected(self) -> None:
        pairs = get_seeds_to_inject(date(2026, 10, 20), per_event=3)
        halloween = [pair for pair in pairs if pair[1] == "halloween"]

        assert len(halloween) == 3
        assert any(event == "christmas" for _, event in pairs)

    def test_the_injected_seeds_rotate_between_days(self) -> None:
        first = [seed for seed, _ in get_seeds_to_inject(date(2026, 10, 20), per_event=3)]
        second = [seed for seed, _ in get_seeds_to_inject(date(2026, 10, 21), per_event=3)]

        assert first != second

    def test_every_seed_of_the_event_is_used_over_the_season(self) -> None:
        used: set[str] = set()
        for day in range(20, 31):
            used.update(
                seed
                for seed, event in get_seeds_to_inject(date(2026, 10, day), per_event=3)
                if event == "halloween"
            )

        assert len(used) == 8

    def test_the_injected_seed_says_where_it_came_from(self) -> None:
        from unittest.mock import MagicMock

        db = MagicMock()
        db.insert_active_seed.return_value = 1
        db.insert_curation_log.return_value = 1

        inject_seasonal_seeds(db, today=date(2026, 10, 20), per_event=2)

        kwargs = db.insert_active_seed.call_args_list[0].kwargs
        assert kwargs["origin"] == "calendar"
        assert kwargs["theme"] == "halloween"
        assert kwargs["seasonal_window_end"] == date(2026, 10, 31)
        assert kwargs["promotion_score"] == CONTEXT_SEED_SCORE

    def test_rotate_seeds_keeps_the_order_of_the_list(self) -> None:
        seeds = ["a", "b", "c", "d"]

        assert rotate_seeds(seeds, 1, 2) == ["b", "c"]

    def test_rotate_seeds_wraps_around(self) -> None:
        seeds = ["a", "b", "c"]

        assert rotate_seeds(seeds, 2, 2) == ["c", "a"]


class TestEvergreenInjection:
    def test_the_evergreen_seeds_are_not_tied_to_a_date(self) -> None:
        # The same themes are available in July as in October.
        summer = get_evergreen_seeds_to_inject(date(2026, 7, 4), per_day=4)
        autumn = get_evergreen_seeds_to_inject(date(2026, 10, 20), per_day=4)

        assert summer and autumn
        assert all(theme for _, theme, _ in summer)

    def test_only_a_few_evergreen_seeds_are_injected_per_day(self) -> None:
        pairs = get_evergreen_seeds_to_inject(date(2026, 10, 20), per_day=4)

        assert len(pairs) == 4

    def test_the_evergreen_seeds_rotate_between_days(self) -> None:
        first = [seed for seed, _, _ in get_evergreen_seeds_to_inject(date(2026, 10, 20), 4)]
        second = [seed for seed, _, _ in get_evergreen_seeds_to_inject(date(2026, 10, 21), 4)]

        assert first != second

    def test_every_theme_is_used_over_the_season(self) -> None:
        used: set[str] = set()
        day = date(2026, 10, 1)
        for _ in range(59):
            used.update(theme for _, theme, _ in get_evergreen_seeds_to_inject(day, 4))
            day = date.fromordinal(day.toordinal() + 1)

        assert used == set(EVERGREEN_SEED_RULES)

    def test_the_injected_seed_says_it_is_evergreen(self) -> None:
        from unittest.mock import MagicMock

        db = MagicMock()
        db.insert_active_seed.return_value = 1
        db.insert_curation_log.return_value = 1

        result = inject_evergreen_seeds(db, today=date(2026, 10, 20), per_day=3)

        assert result["injected"] == 3
        kwargs = db.insert_active_seed.call_args_list[0].kwargs
        assert kwargs["origin"] == "evergreen"
        assert kwargs["theme"] in EVERGREEN_SEED_RULES
        assert kwargs["promotion_score"] == CONTEXT_SEED_SCORE


class TestEnforceCap:
    def test_an_in_season_seed_is_not_archived_ahead_of_an_ordinary_trend(self) -> None:
        seeds = [
            _seed(
                1,
                "halloween mug",
                score=10,
                origin="calendar",
                theme="halloween",
                window_end=date(2026, 10, 31),
            ),
            _seed(2, "pickleball shirt", score=10, origin="trend"),
            _seed(3, "running shirt", score=50, origin="trend"),
        ]

        archives = enforce_cap(
            seeds,
            incoming=0,
            max_active=2,
            briefable_ids={1, 2, 3},
            reserve=0,
            today=date(2026, 10, 20),
            protected_share=0.5,
        )

        assert archives == ["pickleball shirt"]

    def test_an_expired_seasonal_seed_goes_first(self) -> None:
        seeds = [
            _seed(
                1,
                "halloween mug",
                score=10,
                origin="calendar",
                theme="halloween",
                window_end=date(2026, 10, 31),
            ),
            _seed(
                2,
                "christmas mug",
                score=10,
                origin="calendar",
                theme="christmas",
                window_end=date(2026, 12, 25),
            ),
            _seed(3, "cat lover mug", score=10, origin="evergreen", theme="pets"),
        ]

        archives = enforce_cap(
            seeds,
            incoming=0,
            max_active=2,
            briefable_ids={1, 2, 3},
            reserve=0,
            today=date(2026, 11, 2),
        )

        assert "halloween mug" in archives
        assert "cat lover mug" not in archives

    def test_the_evergreen_reserve_is_never_broken(self) -> None:
        seeds = [
            _seed(1, "cat lover mug", score=10, origin="evergreen", theme="pets"),
            _seed(2, "dog mom shirt", score=10, origin="evergreen", theme="pets"),
            _seed(3, "halloween mug", score=10, origin="calendar", theme="halloween"),
        ]

        archives = enforce_cap(
            seeds,
            incoming=0,
            max_active=0,
            briefable_ids={1, 2, 3},
            reserve=0,
            evergreen_reserve=2,
            today=date(2026, 10, 20),
        )

        assert archives == ["halloween mug"]

    def test_an_evergreen_seed_stays_through_its_cooldown(self) -> None:
        seeds = [
            _seed(1, "cat lover mug", score=10, origin="evergreen", theme="pets"),
            _seed(2, "used trend", score=90, origin="trend"),
        ]

        archives = enforce_cap(
            seeds,
            incoming=0,
            max_active=1,
            briefable_ids=set(),
            evergreen_reserve=1,
        )

        assert archives == ["used trend"]

    def test_the_pool_archives_from_the_group_over_its_share(self) -> None:
        protected = [
            _seed(index, f"pivot {index}", score=index, origin="pivot") for index in range(1, 6)
        ]
        ordinary = [
            _seed(10 + index, f"trend {index}", score=100 + index, origin="trend")
            for index in range(1, 3)
        ]
        seeds = protected + ordinary

        archives = enforce_cap(
            seeds,
            incoming=0,
            max_active=6,
            briefable_ids={seed.id for seed in seeds},
            reserve=0,
            protected_share=0.5,
        )

        assert archives == ["pivot 1"]

    def test_a_retired_seed_still_goes_first(self) -> None:
        seeds = [
            _seed(1, "used up seed", score=10, origin="trend"),
            _seed(2, "halloween mug", score=10, origin="calendar", theme="halloween"),
        ]

        archives = enforce_cap(seeds, incoming=0, max_active=1, briefable_ids={2}, reserve=0)

        assert archives == ["used up seed"]


class TestSelectBriefableSeeds:
    def test_evergreen_seeds_survive_a_dominant_season(self) -> None:
        seeds = [
            _seed(index, f"halloween {index}", score=1000, origin="calendar", theme="halloween")
            for index in range(1, 21)
        ] + [
            _seed(21, "cat lover mug", score=1, origin="evergreen", theme="pets"),
        ]

        chosen = select_briefable_seeds(seeds, limit=20, today=date(2026, 10, 20))

        assert "cat lover mug" in [seed.query for seed in chosen]

    def test_the_quotas_hold(self) -> None:
        seeds = (
            [
                _seed(index, f"halloween {index}", score=1000, origin="calendar", theme="halloween")
                for index in range(1, 11)
            ]
            + [
                _seed(100 + index, f"pet {index}", score=500, origin="evergreen", theme="pets")
                for index in range(1, 11)
            ]
            + [
                _seed(200 + index, f"trend {index}", score=100, origin="trend")
                for index in range(1, 11)
            ]
        )

        chosen = select_briefable_seeds(
            seeds,
            limit=20,
            seasonal_quota=6,
            evergreen_quota=8,
            trend_quota=6,
            today=date(2026, 10, 20),
        )

        seasonal = [s for s in chosen if s.is_seasonal]
        evergreen = [s for s in chosen if s.is_evergreen]
        trend = [s for s in chosen if not s.is_seasonal and not s.is_evergreen]
        assert len(seasonal) == 6
        assert len(evergreen) == 8
        assert len(trend) == 6

    def test_an_out_of_season_holiday_seed_is_dropped(self) -> None:
        seeds = [
            _seed(1, "halloween coffee", score=1000, origin="trend"),
            _seed(2, "cat lover mug", score=10, origin="evergreen", theme="pets"),
        ]

        chosen = select_briefable_seeds(seeds, limit=20, today=date(2026, 12, 2))

        assert [seed.query for seed in chosen] == ["cat lover mug"]

    def test_an_expired_seasonal_seed_is_dropped(self) -> None:
        seeds = [
            _seed(
                1,
                "halloween mug",
                score=1000,
                origin="calendar",
                theme="halloween",
                window_end=date(2026, 10, 31),
            ),
            _seed(2, "cat lover mug", score=10, origin="evergreen", theme="pets"),
        ]

        chosen = select_briefable_seeds(seeds, limit=20, today=date(2026, 11, 2))

        assert [seed.query for seed in chosen] == ["cat lover mug"]

    def test_the_shortfall_is_filled_from_the_rest(self) -> None:
        seeds = [
            _seed(1, "halloween mug", score=1000, origin="calendar", theme="halloween"),
            _seed(2, "cat lover mug", score=10, origin="evergreen", theme="pets"),
        ]

        chosen = select_briefable_seeds(seeds, limit=20, today=date(2026, 10, 20))

        assert len(chosen) == 2

    def test_a_devotion_does_not_take_the_window(self) -> None:
        seeds = [
            _seed(
                1, "our lady of guadalupe shirt", score=5000, origin="calendar", theme="guadalupe"
            ),
            _seed(2, "rosary shirt", score=4000, origin="evergreen", theme="faith"),
            _seed(3, "nativity shirt", score=3000, origin="calendar", theme="christmas"),
            _seed(4, "midnight mass shirt", score=3000, origin="calendar", theme="christmas"),
            _seed(5, "catholic mom shirt", score=2000, origin="discovery"),
            _seed(6, "cat lover shirt", score=10, origin="evergreen", theme="pets"),
            _seed(7, "fishing shirt", score=10, origin="evergreen", theme="hobbies"),
            _seed(8, "santa shirt", score=10, origin="calendar", theme="christmas"),
            _seed(9, "christmas family shirt", score=10, origin="calendar", theme="christmas"),
        ]

        chosen = select_briefable_seeds(
            seeds,
            limit=20,
            seasonal_quota=6,
            evergreen_quota=8,
            trend_quota=6,
            today=date(2026, 12, 2),
        )
        queries = [seed.query for seed in chosen]
        devotion = [seed for seed in chosen if is_devotion_seed(seed.query, seed.theme)]

        assert len(devotion) <= 2
        assert "cat lover shirt" in queries
        assert "fishing shirt" in queries
        assert "santa shirt" in queries
        assert "christmas family shirt" in queries

    def test_a_christmas_shirt_fills_a_seasonal_slot_ahead_of_a_mug(self) -> None:
        wearable = [
            _seed(index, f"christmas shirt {index}", score=4500, origin="event", theme="christmas")
            for index in range(1, 6)
        ] + [_seed(6, "elf shirt", score=4500, origin="event", theme="christmas")]
        seeds = (
            wearable
            + [_seed(7, "santa mug", score=5000, origin="event", theme="christmas")]
            + [
                _seed(
                    100 + index, f"pet shirt {index}", score=100, origin="evergreen", theme="pets"
                )
                for index in range(8)
            ]
            + [
                _seed(200 + index, f"hobby shirt {index}", score=100, origin="trend")
                for index in range(6)
            ]
        )

        chosen = select_briefable_seeds(
            seeds,
            limit=20,
            seasonal_quota=6,
            evergreen_quota=8,
            trend_quota=6,
            today=date(2026, 12, 2),
        )

        queries = [seed.query for seed in chosen]
        assert "elf shirt" in queries
        assert "santa mug" not in queries

    def test_a_halloween_trend_does_not_take_the_christmas_slot(self) -> None:
        chosen = select_briefable_seeds(
            [
                _seed(1, "elf shirt", score=4500, origin="event", theme="christmas"),
                _seed(2, "halloween pajama shirt", score=5000, origin="trend"),
            ],
            limit=20,
            seasonal_quota=6,
            evergreen_quota=8,
            trend_quota=6,
            today=date(2026, 12, 2),
        )

        by_query = {seed.query: seed for seed in chosen}
        assert by_query["elf shirt"].is_seasonal
        assert "halloween pajama shirt" not in by_query

    def test_the_limit_is_respected(self) -> None:
        seeds = [
            _seed(index, f"seed {index}", score=index, origin="trend") for index in range(1, 51)
        ]

        chosen = select_briefable_seeds(seeds, limit=20)

        assert len(chosen) == 20


class TestHolidayMatcher:
    def test_unambiguous_holiday_names_match(self) -> None:
        assert holiday_theme_for_query("halloween coffee") == "halloween"
        assert holiday_theme_for_query("mothers day brunch") == "mothers_day"
        assert holiday_theme_for_query("fourth of july picnic") == "independence_day"

    def test_broad_theme_words_are_not_used_for_removal(self) -> None:
        assert event_theme_for_query("teacher shirt") == "back_to_school"
        assert holiday_theme_for_query("teacher shirt") is None
        assert holiday_theme_for_query("best mom shirt") is None
        assert holiday_theme_for_query("nativity shirt") is None

    def test_the_match_is_a_whole_word(self) -> None:
        assert holiday_theme_for_query("christmas") == "christmas"
        assert holiday_theme_for_query("notchristmas") is None
