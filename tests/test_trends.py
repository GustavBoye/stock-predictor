import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from trends import (
    DEFAULT_TERMS,
    MAX_TERMS,
    TERM_GROUPS,
    RateLimited,
    TrendsCache,
    TrendsError,
    align_to_trading_days,
    fetch_missing,
    low_volume,
    normalize_terms,
    prepare_trends,
    term_states,
    weekly_features,
)


def weekly_series(weeks=120, seed=0, start="2022-01-02"):
    index = pd.date_range(start, periods=weeks, freq="7D")  # Sundays, like Google's weeks
    rng = np.random.default_rng(seed)
    return pd.Series(np.clip(50 + np.cumsum(rng.normal(0, 4, weeks)), 3, 100).round(), index=index)


class TrendsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.cache = TrendsCache(Path(self.directory.name) / "trends.sqlite3")

    def tearDown(self):
        self.directory.cleanup()

    def test_default_terms_are_valid_and_within_the_limit(self):
        self.assertEqual(normalize_terms(DEFAULT_TERMS), DEFAULT_TERMS)

    def test_every_suggested_group_term_is_valid_and_unique(self):
        every = [term for group in TERM_GROUPS.values() for term in group["terms"]]
        self.assertEqual(normalize_terms(every[:MAX_TERMS]), every[:MAX_TERMS])
        self.assertEqual(len(every), len({term.lower() for term in every}), "a term appears in two groups")
        self.assertGreaterEqual(len(TERM_GROUPS), 8)
        self.assertTrue(all(group["description"] and len(group["terms"]) >= 4 for group in TERM_GROUPS.values()))
        union = {term.lower() for term in every}
        self.assertTrue(all(term.lower() in union for term in DEFAULT_TERMS), "the starter list should come from the groups")

    def test_term_cleaning_dedupes_and_rejects_bad_input(self):
        self.assertEqual(normalize_terms(" Recession,\nrecession ;  gold   price "), ["Recession", "gold price"])
        with self.assertRaises(ValueError):
            normalize_terms("fine, <script>")
        with self.assertRaises(ValueError):
            normalize_terms([f"term {number}" for number in range(MAX_TERMS + 1)])

    def test_a_weeks_value_is_only_used_from_the_monday_after_it_ends(self):
        weekly = pd.DataFrame({"x": np.arange(1.0, 21.0)}, index=pd.date_range("2024-01-07", periods=20, freq="7D"))
        trading = pd.bdate_range("2024-01-08", "2024-05-31")  # Mondays to Fridays only

        aligned = align_to_trading_days(weekly, trading)["x"]

        for day in trading:
            week_start = day - pd.Timedelta(days=(day.dayofweek + 1) % 7)  # the Sunday that started this day's week
            expected = weekly["x"].get(week_start - pd.Timedelta(days=7))  # the previous, finished week
            if expected is None:
                self.assertTrue(np.isnan(aligned[day]))
            else:
                self.assertEqual(aligned[day], expected, f"{day.date()} must not see its own (unfinished) week")

    def test_weekly_features_never_look_at_later_weeks(self):
        series = weekly_series()
        base = weekly_features(pd.DataFrame({"x": series}))["x"]
        altered = series.copy()
        altered.iloc[80:] = 100.0  # rewrite the future
        changed = weekly_features(pd.DataFrame({"x": altered}))["x"]

        pd.testing.assert_series_equal(base.iloc[:80], changed.iloc[:80])
        self.assertTrue(base.iloc[FEATURE_START:].abs().max() <= 5)

    def test_flat_or_tiny_series_are_flagged_as_low_volume(self):
        self.assertTrue(low_volume(pd.Series([0.0] * 100)))
        self.assertTrue(low_volume(pd.Series([0.0, 1.0, 2.0] * 40)))
        self.assertTrue(low_volume(weekly_series(weeks=10)))
        self.assertFalse(low_volume(weekly_series()))

    def test_cache_round_trip_replaces_a_terms_whole_series(self):
        self.cache.replace("Recession", weekly_series(weeks=60))
        self.cache.replace("Recession", weekly_series(weeks=40, seed=3))
        loaded = self.cache.load(["Recession", "inflation"])

        self.assertEqual(list(loaded.columns), ["Recession"])
        self.assertEqual(loaded["Recession"].notna().sum(), 40)
        self.assertEqual(self.cache.log(["Recession"])["Recession"]["weeks"], 40)

    def test_status_reports_missing_saved_stale_and_low_volume_terms(self):
        self.cache.replace("good", weekly_series())
        self.cache.replace("flat", pd.Series(0.0, index=weekly_series().index))
        later = pd.Timestamp.now(tz="UTC").to_pydatetime() + pd.Timedelta(days=30)
        states = {item["term"]: item["state"] for item in term_states(["good", "flat", "absent"], self.cache)}
        stale = {item["term"]: item["state"] for item in term_states(["good"], self.cache, now=later)}

        self.assertEqual(states, {"good": "saved", "flat": "low_volume", "absent": "missing"})
        self.assertEqual(stale["good"], "stale")

    def test_fetching_saves_terms_pauses_between_requests_and_reports_progress(self):
        events, naps = [], []
        result = fetch_missing(
            ["a b", "c d"], cache=self.cache, fetcher=lambda term: weekly_series(seed=len(term)),
            sleep=naps.append, pause=3, emit=events.append,
        )

        self.assertEqual(result["saved"], ["a b", "c d"])
        self.assertEqual(naps, [1, 1, 1])  # only between the two requests
        self.assertEqual([event["type"] for event in events], ["trend_start", "trend_saved", "trend_start", "trend_saved"])

    def test_rate_limiting_stops_the_run_but_keeps_what_was_saved(self):
        calls = []

        def fetcher(term):
            calls.append(term)
            if term == "second":
                raise RateLimited("429")
            return weekly_series()

        result = fetch_missing(["first", "second", "third"], cache=self.cache, fetcher=fetcher, sleep=lambda _: None, pause=0)

        self.assertEqual(result["saved"], ["first"])
        self.assertTrue(result["stopped_by_limit"])
        self.assertEqual(calls.count("second"), 3)  # tried, waited, retried, then gave up
        self.assertNotIn("third", calls)
        self.assertEqual(list(self.cache.load(["first", "second", "third"]).columns), ["first"])

    def test_a_term_without_data_fails_alone(self):
        def fetcher(term):
            if term == "none":
                raise TrendsError("Google Trends returned no data for this term.")
            return weekly_series()

        result = fetch_missing(["none", "ok term"], cache=self.cache, fetcher=fetcher, sleep=lambda _: None, pause=0)
        self.assertEqual(result["saved"], ["ok term"])
        self.assertEqual(result["failed"][0]["term"], "none")

    def test_prepare_drops_unusable_terms_and_trims_to_full_coverage(self):
        weekly = pd.DataFrame({"good": weekly_series(), "flat": 0.0})
        trading = pd.bdate_range("2022-01-03", "2024-03-29")

        aligned, dropped = prepare_trends(weekly, trading, ["good", "flat", "missing"])

        self.assertEqual(list(aligned.columns), ["good"])
        self.assertIn("flat", dropped)
        self.assertEqual(dropped["missing"], "not fetched yet")
        self.assertFalse(aligned.isna().any().any())
        self.assertGreater(aligned.index[0], pd.Timestamp("2022-01-03") + pd.Timedelta(weeks=12))
        with self.assertRaises(TrendsError):
            prepare_trends(weekly[["flat"]], trading, ["flat"])


FEATURE_START = 30


if __name__ == "__main__":
    unittest.main()
