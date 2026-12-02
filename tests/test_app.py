import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from app import DEFAULT_TICKERS, app, parse_model_options
from trends import TrendsCache


def make_history(seed=0, days=700):
    rng = np.random.default_rng(seed)
    close = 40 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
    return pd.DataFrame(
        {"Close": close, "Open": close, "High": close * 1.01, "Low": close * 0.99,
         "Volume": rng.integers(1_000, 5_000, days).astype(float)},
        index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days),
    )


FAST_SETTINGS = {
    "period": "5y", "horizon": 5, "context_windows": [16], "ensemble_members": 2,
    "max_epochs": 30, "patience": 4, "batch_size": 32,
}


class DashboardApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def wait_for(self, job_id):
        events = []
        for _ in range(1200):
            status = self.client.get(f"/api/jobs/{job_id}?since={len(events)}").json
            events.extend(status["events"])
            if status["status"] != "running":
                return status, events
            time.sleep(0.25)
        self.fail("job did not finish")

    def test_full_original_watchlist_is_available_in_dashboard(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Define models", response.data)
        self.assertIn(b"FCX", response.data)
        self.assertEqual(len(DEFAULT_TICKERS), 118)

    def test_model_options_default_to_the_notebook_ranges(self):
        options = parse_model_options({})
        self.assertEqual(options["architecture"]["spatial_dropout"], (0.4, 0.85))
        self.assertEqual(options["architecture"]["conv_blocks"], (2, 4))
        self.assertEqual(options["fields"], ["close", "volume", "high", "low"])

    def test_model_options_reject_bad_ranges_and_windows(self):
        with self.assertRaises(ValueError):
            parse_model_options({"conv_blocks": [4, 2]})
        with self.assertRaises(ValueError):
            parse_model_options({"context_windows": [128]})
        with self.assertRaises(ValueError):
            parse_model_options({"fields": ["close", "rsi"]})

    def test_fetch_endpoint_returns_saved_history_summary(self):
        history = make_history(days=2)
        with patch("app.fetch_history", return_value=history):
            response = self.client.post("/api/fetch", json={"tickers": ["AAPL"], "period": "2y"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["results"][0]["rows"], 2)

    def test_data_status_reports_cached_and_missing_tickers(self):
        coverage = {"AAPL": {"rows": 500, "first_date": "2020-01-02", "last_date": "2026-10-05",
                             "fetched_at": "2026-10-06T06:00:00+00:00", "requested_from": "2021-10-06"}}
        with patch("app.price_history_cache.coverage", return_value=coverage):
            response = self.client.get("/api/data/status?tickers=AAPL,ZZZZ&period=5y")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["missing"], ["ZZZZ"])
        self.assertEqual(response.json["results"][0]["ticker"], "AAPL")
        self.assertTrue(response.json["results"][0]["covers_period"])
        self.assertIsNotNone(response.json["oldest_fetch_hours"])

    def test_history_preview_includes_quality_checks(self):
        with patch("app.price_history_cache.load", return_value=make_history(days=300)):
            response = self.client.get("/api/data/history/AAPL?period=5y")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json["close"]), 300)
        labels = [check["label"] for check in response.json["checks"]]
        self.assertIn("No missing values", labels)
        self.assertEqual(len(response.json["recent"]), 8)

    def test_evaluation_job_trains_one_joint_model_and_grades_every_stock(self):
        histories = {ticker: make_history(seed) for seed, ticker in enumerate(["AAA", "BBB", "CCC"])}
        with patch("app.fetch_history", side_effect=lambda ticker, *_: histories[ticker]):
            started = self.client.post("/api/evaluate/start", json={
                **FAST_SETTINGS, "tickers": list(histories), "test_months": 2,
            })
            self.assertEqual(started.status_code, 200)
            self.assertEqual(started.json["total_networks"], 2)
            status, events = self.wait_for(started.json["job_id"])

        self.assertEqual(status["status"], "finished", status.get("error"))
        types = [event["type"] for event in events]
        self.assertEqual(types.count("member"), 2)
        self.assertIn("epoch", types)
        self.assertEqual(types.count("ticker_done"), 3)
        response = status["response"]
        self.assertEqual(len(response["results"]), 3)
        self.assertIn("series", response["results"][0])
        self.assertIn("SeparableConv1D", response["members"][0]["members"][0]["architecture"])

    def test_final_job_forecasts_every_stock(self):
        histories = {ticker: make_history(seed) for seed, ticker in enumerate(["AAA", "BBB"])}
        with patch("app.fetch_history", side_effect=lambda ticker, *_: histories[ticker]):
            started = self.client.post("/api/train/start", json={**FAST_SETTINGS, "tickers": list(histories)})
            status, events = self.wait_for(started.json["job_id"])

        self.assertEqual(status["status"], "finished", status.get("error"))
        self.assertEqual(len(status["response"]["results"]), 2)
        self.assertNotIn("test_mae", status["response"]["results"][0])

    def test_job_can_be_cancelled(self):
        histories = {ticker: make_history(seed) for seed, ticker in enumerate(["AAA", "BBB"])}
        with patch("app.fetch_history", side_effect=lambda ticker, *_: histories[ticker]):
            started = self.client.post("/api/evaluate/start", json={
                **FAST_SETTINGS, "tickers": list(histories), "max_epochs": 200, "patience": 32,
            })
            self.client.post(f"/api/jobs/{started.json['job_id']}/cancel")
            status, _ = self.wait_for(started.json["job_id"])
        self.assertEqual(status["status"], "cancelled")

    def test_model_summary_endpoint_returns_layers_and_a_benchmark(self):
        response = self.client.post("/api/model/summary", json={
            "channels": 80, "outputs": 20, "context_windows": [32], "conv_width": 16, "conv_blocks": [2, 3],
            "measure": True, "batch_size": 16,
        })

        self.assertEqual(response.status_code, 200)
        self.assertGreater(len(response.json["layers"]), 8)
        self.assertGreater(response.json["step_seconds"], 0)
        self.assertEqual(response.json["input_shape"], [80, 32])

    def test_model_summary_rejects_bad_design_values(self):
        for bad in ({"conv_width": 50}, {"kernel_size": 4}, {"stride": 3}, {"input_dropout_enabled": "yes"}):
            response = self.client.post("/api/model/summary", json={"channels": 80, "outputs": 20, **bad})
            self.assertEqual(response.status_code, 400, bad)

    def test_status_exposes_the_latest_preliminary_result_and_members_can_be_skipped(self):
        histories = {ticker: make_history(seed) for seed, ticker in enumerate(["AAA", "BBB", "CCC"])}
        with patch("app.fetch_history", side_effect=lambda ticker, *_: histories[ticker]):
            started = self.client.post("/api/evaluate/start", json={
                **FAST_SETTINGS, "tickers": list(histories), "ensemble_members": 3, "test_months": 2,
            })
            job_id = started.json["job_id"]
            skip = self.client.post(f"/api/jobs/{job_id}/skip", json={"context_window": 16, "member": 3, "action": "discard"})
            self.assertEqual(skip.status_code, 200)
            seen_partial, events = None, []
            for _ in range(1200):
                status = self.client.get(f"/api/jobs/{job_id}?since={len(events)}&partial_since=0").json
                events.extend(status["events"])
                if status.get("partial"):
                    seen_partial = status["partial"]
                if status["status"] != "running":
                    break
                time.sleep(0.25)

        self.assertEqual(status["status"], "finished", status.get("error"))
        self.assertIsNotNone(seen_partial)
        self.assertEqual(len(seen_partial["response"]["results"]), 3)
        self.assertNotIn("partial", [event["type"] for event in events])  # partials are not queued as events
        self.assertTrue(any(event["type"] == "member_skipped" and event["member"] == 3 for event in events))
        self.assertEqual(status["response"]["results"][0]["ensemble_members"], 2)
        self.assertEqual(status["response"]["members"][0]["subsets"][-1]["kept"], 2)
        self.assertEqual(len(status["response"]["members"][0]["dependence"]["tickers"]), 3)
        self.assertNotIn("dependence", seen_partial["response"]["members"][0])
        self.assertIn("dependence_start", [event["type"] for event in events])
        self.assertEqual(seen_partial["response"]["members"][0]["context_window"], 16)

    def test_skip_endpoint_validates_its_input(self):
        self.assertEqual(self.client.post("/api/jobs/nope/skip", json={"context_window": 16, "member": 1}).status_code, 404)
        started_id = "x"
        self.assertEqual(self.client.post(f"/api/jobs/{started_id}/skip", json={"member": 0}).status_code, 400)
        self.assertEqual(self.client.post("/api/jobs/nope/skip", json={"context_window": 16, "member": 1, "action": "explode"}).status_code, 400)

    def test_more_max_epoch_options_are_accepted(self):
        for epochs in (300, 500, 1000):
            self.assertEqual(parse_model_options({"max_epochs": epochs})["training"]["max_epochs"], epochs)
        with self.assertRaises(ValueError):
            parse_model_options({"max_epochs": 400})

    def test_auto_skip_settings_are_validated(self):
        self.assertEqual(parse_model_options({"skip_threshold": 0.98, "skip_after_epochs": 10})["training"]["skip_threshold"], 0.98)
        with self.assertRaises(ValueError):
            parse_model_options({"skip_threshold": 0.5})
        with self.assertRaises(ValueError):
            parse_model_options({"skip_after_epochs": 7})

    # ---- Google Trends (optional)
    def trends_cache_with(self, terms, weeks=170):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        cache = TrendsCache(Path(directory.name) / "t.sqlite3")
        rng = np.random.default_rng(9)
        index = pd.date_range("2023-06-04", periods=weeks, freq="7D")
        for term in terms:
            cache.replace(term, pd.Series(np.clip(50 + np.cumsum(rng.normal(0, 4, weeks)), 3, 100).round(), index=index))
        return cache

    def test_trends_are_off_by_default_and_validated_when_on(self):
        self.assertFalse(parse_model_options({})["trends"]["enabled"])
        on = parse_model_options({"trends_enabled": True, "trend_terms": "recession, gold price"})["trends"]
        self.assertEqual((on["terms"], on["compare"]), (["recession", "gold price"], True))
        with self.assertRaises(ValueError):
            parse_model_options({"trends_enabled": True, "trend_terms": "<bad>"})
        with self.assertRaises(ValueError):
            parse_model_options({"trends_enabled": True, "trend_terms": []})
        self.assertFalse(parse_model_options({"trends_enabled": False, "trend_terms": "<bad>"})["trends"]["enabled"])

    def test_trends_status_endpoint_lists_saved_and_missing_terms(self):
        cache = self.trends_cache_with(["recession"])
        with patch("trends.trends_cache", cache), patch("trends.term_states.__defaults__", (cache, None)):
            response = self.client.get("/api/trends/status?terms=recession,inflation")

        self.assertEqual(response.status_code, 200)
        states = {item["term"]: item["state"] for item in response.json["terms"]}
        self.assertEqual(states, {"recession": "saved", "inflation": "missing"})
        self.assertEqual(response.json["counts"]["missing"], 1)
        self.assertGreater(len(response.json["suggested"]), 10)
        self.assertIn("Commodities & energy", response.json["groups"])

    def test_trend_series_endpoint_returns_charts_checks_and_a_lead_lag_correlation(self):
        cache = self.trends_cache_with(["recession"], weeks=200)
        with patch("app.trends_cache", cache), patch("app.price_history_cache.load", return_value=make_history(days=1400)):
            response = self.client.get("/api/trends/series?term=recession&ticker=AAPL")
            missing = self.client.get("/api/trends/series?term=inflation")

        self.assertEqual(response.status_code, 200)
        data = response.json
        self.assertEqual(len(data["dates"]), 200)
        self.assertEqual(len(data["z"]), 200)
        self.assertIsNone(data["z"][0])  # no score until 13 weeks of history exist
        self.assertEqual(data["available"][0], (pd.Timestamp(data["dates"][0]) + pd.Timedelta(days=7)).strftime("%Y-%m-%d"))
        self.assertEqual(len(data["checks"]), 4)
        self.assertEqual(data["stock"]["lags"], list(range(-4, 5)))
        self.assertEqual(len(data["stock"]["correlation"]), 9)
        self.assertGreater(data["stock"]["samples"], 60)
        self.assertEqual(missing.status_code, 404)

    def test_trends_fetch_runs_as_a_job_and_only_requests_missing_terms(self):
        cache = self.trends_cache_with(["recession"])
        seen = []

        def fake_fetch(todo, emit):
            seen.extend(todo)
            emit({"type": "trend_saved", "term": todo[0], "weeks": 10, "position": 1, "total": len(todo)})
            return {"saved": list(todo), "failed": [], "stopped_by_limit": False}

        with patch("app.term_states", side_effect=lambda terms: __import__("trends").term_states(terms, cache)),                 patch("app.fetch_missing", side_effect=lambda todo, emit: fake_fetch(todo, emit)):
            started = self.client.post("/api/trends/fetch", json={"terms": ["recession", "inflation"]})
            self.assertEqual(started.status_code, 200)
            self.assertEqual(started.json["total_networks"], 1)
            status, events = self.wait_for(started.json["job_id"])
            nothing = self.client.post("/api/trends/fetch", json={"terms": ["recession"]})

        self.assertEqual(seen, ["inflation"])
        self.assertEqual(status["status"], "finished")
        self.assertEqual(status["response"]["saved"], ["inflation"])
        self.assertEqual(nothing.status_code, 400)

    def test_evaluation_with_trends_compares_against_a_no_trends_run(self):
        histories = {ticker: make_history(seed) for seed, ticker in enumerate(["AAA", "BBB", "CCC"])}
        cache = self.trends_cache_with(["recession", "gold price"])
        with patch("app.fetch_history", side_effect=lambda ticker, *_: histories[ticker]), patch("app.trends_cache", cache):
            started = self.client.post("/api/evaluate/start", json={
                **FAST_SETTINGS, "tickers": list(histories), "test_months": 2,
                "trends_enabled": True, "trend_terms": ["recession", "gold price"], "trends_compare": True,
            })
            self.assertEqual(started.status_code, 200)
            self.assertEqual(started.json["total_networks"], 4)  # two members, each with and without trends
            status, events = self.wait_for(started.json["job_id"])

        self.assertEqual(status["status"], "finished", status.get("error"))
        response = status["response"]
        phases = [event["phase"] for event in events if event["type"] == "member"]
        self.assertEqual(sorted(phases), ["baseline", "baseline", "evaluate", "evaluate"])
        self.assertIn("comparison_start", [event["type"] for event in events])
        self.assertEqual(len(response["baseline"]), 3)
        self.assertEqual(response["trends"]["terms"], ["recession", "gold price"])
        self.assertTrue(response["trends"]["compare"])
        self.assertEqual(response["members"][0]["dependence"]["terms"], ["recession", "gold price"])
        self.assertEqual(len(response["members"][0]["dependence"]["share"][0]), 3 + 2)
        self.assertEqual(len(response["members"][0]["dependence"]["term_effect"]["per_term"]), 2)
        self.assertEqual(response["baseline"][0]["test_samples"], response["results"][0]["test_samples"])

    def test_evaluation_refuses_to_start_when_trend_terms_are_not_saved(self):
        cache = self.trends_cache_with(["recession"])
        with patch("app.trends_cache", cache):
            response = self.client.post("/api/evaluate/start", json={
                **FAST_SETTINGS, "tickers": ["AAA", "BBB"], "trends_enabled": True, "trend_terms": ["recession", "inflation"],
            })
        self.assertEqual(response.status_code, 400)
        self.assertIn("inflation", response.json["error"])

    def test_unknown_job_is_404(self):
        self.assertEqual(self.client.get("/api/jobs/nope").status_code, 404)


if __name__ == "__main__":
    unittest.main()
