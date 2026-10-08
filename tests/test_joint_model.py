import random
import unittest

import numpy as np
import pandas as pd
import torch

from joint_model import (
    DEFAULT_ARCHITECTURE,
    DEFAULT_TRAINING,
    JointNet,
    assemble_panel,
    build_windows,
    draw_architecture,
    evaluate_joint,
    dependence_matrix,
    mirror_windows,
    return_correlation,
    summarize_network,
    term_usefulness,
    trend_correlation,
    train_final_joint,
)


def make_histories(count=6, days=700, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    histories = {}
    for number in range(count):
        close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
        histories[f"T{number}"] = pd.DataFrame({
            "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
            "Volume": rng.integers(1_000, 5_000, days).astype(float),
        }, index=index)
    return histories


def settings(**overrides):
    base = {
        "fields": ["close", "volume", "high", "low"],
        "horizon": 5,
        "target_type": "average",
        "ensemble_members": 2,
        "architecture": dict(DEFAULT_ARCHITECTURE),
        "training": {**DEFAULT_TRAINING, "max_epochs": 6, "patience": 3},
    }
    base.update(overrides)
    return base


class JointModelTests(unittest.TestCase):
    def test_windows_put_every_stock_and_field_in_channels(self):
        histories = make_histories(count=3)
        panel, kept, excluded = assemble_panel(histories, ["close", "volume", "high", "low"])
        X, y, origins, channel_fields = build_windows(panel, ["close", "volume", "high", "low"], 32, 5, "average")

        self.assertEqual(X.shape[1:], (32, 12))
        self.assertEqual(y.shape[1], 3)
        self.assertEqual(channel_fields[:3], ["close"] * 3)
        self.assertTrue((X >= 0).all() and (X <= 1).all())
        self.assertTrue(np.isnan(y[-1]).all())
        close = panel["close"].to_numpy()
        expected = close[origins[0] + 1:origins[0] + 6, 0].mean() / close[origins[0], 0] - 1
        self.assertAlmostEqual(float(y[0, 0]), expected, places=5)

    def test_stocks_without_full_history_are_excluded_with_a_reason(self):
        histories = make_histories(count=3)
        histories["NEW"] = histories["T0"].iloc[-100:]
        _, kept, excluded = assemble_panel(histories, ["close"])
        self.assertNotIn("NEW", kept)
        self.assertIn("NEW", excluded)

    def test_mirror_flips_prices_but_not_volume(self):
        X = np.random.default_rng(1).random((4, 8, 4)).astype(np.float32)
        fields = ["close", "volume", "high", "low"]
        mirrored = mirror_windows(X, fields)
        np.testing.assert_allclose(mirrored[:, :, 0], 1 - X[:, :, 0])
        np.testing.assert_allclose(mirrored[:, :, 1], X[:, :, 1])
        np.testing.assert_allclose(mirrored[:, :, 2], 1 - X[:, :, 3])

    def test_random_architectures_stay_in_range_and_run(self):
        rng = random.Random(3)
        for _ in range(10):
            arch = draw_architecture(DEFAULT_ARCHITECTURE, rng)
            self.assertTrue(0.4 <= arch["spatial_dropout"] <= 0.85)
            self.assertTrue(2 <= arch["conv_blocks"] <= 4)
            net = JointNet(channels=12, steps=32, outputs=3, arch=arch)
            self.assertEqual(net(torch.rand(5, 12, 32)).shape, (5, 3))

    def test_evaluation_trains_before_hidden_months_and_reports_progress(self):
        histories = make_histories()
        events = []
        results, excluded, info, skipped, extras = evaluate_joint(histories, settings(), 32, 3, events.append)

        self.assertEqual(len(results), 6)
        hidden_start = histories["T0"].index[-1] - pd.DateOffset(months=3)
        self.assertGreaterEqual(pd.Timestamp(results[0]["test_start"]), hidden_start)
        self.assertEqual(len(info), 2)
        self.assertIn("SeparableConv1D", info[0]["architecture"])
        self.assertTrue(any(event["type"] == "epoch" for event in events))
        self.assertEqual(sum(event["type"] == "member" for event in events), 2)
        self.assertTrue(np.isfinite(results[0]["test_mae"]))

    def test_final_training_refits_and_forecasts_every_stock(self):
        histories = make_histories(count=4)
        events = []
        results, _, info, skipped = train_final_joint(histories, settings(), 16, events.append)

        self.assertEqual(len(results), 4)
        self.assertTrue(all(np.isfinite(item["forecast_price"]) for item in results))
        self.assertTrue(any(event.get("step") == "refit" for event in events if event["type"] == "epoch"))

    def test_summary_counts_match_the_real_network(self):
        ranges = {**DEFAULT_ARCHITECTURE, "conv_blocks": (3, 3), "randomize": False}
        summary = summarize_network(40, 32, 10, ranges)
        net = JointNet(40, 32, 10, summary["architecture"])

        self.assertEqual(summary["params"], sum(p.numel() for p in net.parameters()))
        self.assertEqual(sum(layer["params"] for layer in summary["layers"]), summary["params"])
        self.assertEqual(summary["layers"][-1]["shape"], [10])
        shares = sum(layer["macs_share"] for layer in summary["layers"])
        self.assertAlmostEqual(shares, 1.0, places=6)
        self.assertEqual(summary["params"], summary["notebook_params"])

    def test_narrow_convolutions_are_much_cheaper_than_the_notebook_design(self):
        ranges = {**DEFAULT_ARCHITECTURE, "conv_blocks": (2, 2), "randomize": False, "conv_width": 16,
                  "input_dropout_enabled": False, "kernel_size": 5}
        summary = summarize_network(120, 32, 30, ranges, benchmark={"batch_size": 8})

        self.assertLess(summary["macs"] * 3, summary["notebook_macs"])
        self.assertLess(summary["params"] * 3, summary["notebook_params"])
        self.assertGreater(summary["step_seconds"], 0)
        self.assertLessEqual(summary["params_range"][0], summary["params_range"][1])
        net = JointNet(120, 32, 30, summary["architecture"])
        self.assertEqual(net(torch.rand(3, 120, 32)).shape, (3, 30))

    def test_each_finished_member_reports_a_preliminary_result(self):
        histories = make_histories(count=4)
        events = []
        results, _, _, _, _ = evaluate_joint(histories, settings(ensemble_members=3), 16, 3, events.append)

        partials = [event for event in events if event["type"] == "partial"]
        self.assertEqual([event["members_done"] for event in partials], [1, 2, 3])
        self.assertEqual(partials[0]["results"][0]["ensemble_members"], 1)
        self.assertEqual(len(partials[0]["results"]), 4)
        self.assertIn("series", partials[0]["results"][0])
        self.assertEqual(partials[-1]["results"][0]["test_mae"], results[0]["test_mae"])

    def test_best_member_subsets_are_ranked_by_validation_loss_and_grade_the_ensemble(self):
        events = []
        results, _, info, _, extras = evaluate_joint(
            make_histories(count=5), settings(ensemble_members=4), 16, 3, events.append,
        )

        subsets = extras["subsets"]
        self.assertEqual([row["kept"] for row in subsets], [1, 2, 3, 4])
        losses = {record["member"]: record["val_loss"][record["best_epoch"] - 1] for record in info}
        best_first = sorted(losses, key=losses.get)
        self.assertEqual(subsets[0]["members"], best_first[:1])
        self.assertEqual(subsets[2]["members"], best_first[:3])
        self.assertEqual(subsets[-1]["stocks"], 5)
        # using every member must reproduce the normal ensemble grade
        from statistics import median
        normal = median(1 - item["test_mae"] / item["baseline_mae"] for item in results)
        self.assertAlmostEqual(subsets[-1]["median_skill"], normal, places=6)
        self.assertTrue(all("subsets" in event for event in events if event["type"] == "partial"))

    def test_dependence_finds_the_stock_a_prediction_really_uses(self):
        n_stocks, days = 4, 8

        class Reads:
            """Predicts every stock's change from stock 2's last close only; stock 3 additionally uses itself."""
            def predict(self, X):
                out = np.zeros((len(X), n_stocks))
                out[:, :] = X[:, -1, [2]]            # channel block 0 = close prices
                out[:, 3] += X[:, -1, 3]
                return out

        X = np.random.default_rng(0).random((60, days, n_stocks * 2)).astype(np.float32)
        share = dependence_matrix([Reads()], X, n_stocks)

        self.assertEqual(share.shape, (4, 4))
        np.testing.assert_allclose(share.sum(axis=1), 1.0, atol=1e-6)
        self.assertGreater(share[0, 2], 0.95)             # stock 0 relies on stock 2
        self.assertLess(share[0, 1], 0.01)                 # and not on stock 1
        self.assertGreater(share[3, 3], 0.2)               # stock 3 also relies on itself
        self.assertGreater(share[3, 2], 0.2)

    def test_return_correlation_matches_numpy_on_a_known_pair(self):
        index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=60)
        base = np.random.default_rng(1).normal(0, 0.01, 60)
        prices = pd.DataFrame({
            "A": 100 * np.cumprod(1 + base), "B": 100 * np.cumprod(1 + base), "C": 100 * np.cumprod(1 - base),
        }, index=index)
        matrix = return_correlation(prices)
        self.assertAlmostEqual(matrix[0, 1], 1.0, places=6)
        self.assertLess(matrix[0, 2], -0.9)

    def test_evaluation_includes_a_dependence_matrix_for_every_stock(self):
        _, _, _, _, extras = evaluate_joint(make_histories(count=5), settings(ensemble_members=2), 16, 3)
        dependence = extras["dependence"]

        self.assertEqual(len(dependence["tickers"]), 5)
        self.assertEqual(np.array(dependence["share"]).shape, (5, 5))
        self.assertAlmostEqual(sum(dependence["share"][0]), 1.0, places=2)
        self.assertEqual(np.array(dependence["correlation"]).shape, (5, 5))
        self.assertLessEqual(dependence["samples"], 48)

    def test_final_training_also_reports_preliminary_forecasts(self):
        events = []
        train_final_joint(make_histories(count=3), settings(ensemble_members=2), 16, events.append)
        partials = [event for event in events if event["type"] == "partial"]
        self.assertEqual([event["members_done"] for event in partials], [1, 2])
        self.assertTrue(all("forecast_price" in item for item in partials[0]["results"]))

    def test_user_can_discard_a_member_and_stop_another_early(self):
        class Control:
            def pending_action(self, phase, window, member):
                return {1: "discard", 2: "stop"}.get(member)

        events = []
        _, _, info, skipped, _ = evaluate_joint(
            make_histories(count=4), settings(ensemble_members=3, control=Control(),
            training={**DEFAULT_TRAINING, "max_epochs": 12, "patience": 8}), 16, 3, events.append,
        )

        self.assertEqual([item["member"] for item in skipped], [1])
        self.assertEqual(skipped[0]["by"], "user")
        self.assertEqual([record["member"] for record in info], [2, 3])
        stopped = next(record for record in info if record["member"] == 2)
        self.assertEqual(len(stopped["val_loss"]), 1)  # ended after its first epoch, best weights kept
        self.assertTrue(any(event["type"] == "member_skipped" for event in events))

    def test_members_with_weak_validation_are_skipped_automatically(self):
        events = []
        with self.assertRaises(Exception) as caught:
            evaluate_joint(
                make_histories(count=4),
                settings(ensemble_members=2, training={**DEFAULT_TRAINING, "max_epochs": 6, "patience": 3,
                                                       "skip_threshold": 0.05, "skip_after_epochs": 2}),
                16, 3, events.append,
            )

        self.assertIn("Every ensemble member was skipped", str(caught.exception))
        skipped = [event for event in events if event["type"] == "member_skipped"]
        self.assertEqual(len(skipped), 2)
        self.assertTrue(all(event["by"] == "auto" and "above your 0.05 limit" in event["reason"] for event in skipped))

    def test_a_lenient_limit_keeps_members(self):
        _, _, info, skipped, _ = evaluate_joint(
            make_histories(count=4),
            settings(ensemble_members=2, training={**DEFAULT_TRAINING, "max_epochs": 4, "patience": 3,
                                                   "skip_threshold": 5.0, "skip_after_epochs": 2}),
            16, 3,
        )
        self.assertEqual(len(info), 2)
        self.assertEqual(skipped, [])

    # ---- Google Trends inputs
    def trends_settings(self, use=True, terms=("recession", "inflation")):
        rng = np.random.default_rng(5)
        weeks = pd.date_range("2023-01-01", periods=190, freq="7D")  # Sundays
        weekly = pd.DataFrame({term: np.clip(50 + np.cumsum(rng.normal(0, 4, len(weeks))), 3, 100).round() for term in terms}, index=weeks)
        return {"weekly": weekly, "terms": list(terms), "use": use}

    def test_trend_terms_become_extra_channels_after_the_stock_channels(self):
        histories = make_histories(count=3)
        panel, _, _ = assemble_panel(histories, ["close", "volume"])
        extra = pd.DataFrame({"a": 0.5, "b": -0.5}, index=panel["close"].index)

        X, y, origins, channel_fields = build_windows(panel, ["close", "volume"], 16, 5, "average", extra)

        self.assertEqual(X.shape[2], 3 * 2 + 2)
        self.assertEqual(channel_fields[-2:], ["trend", "trend"])
        self.assertEqual(y.shape[1], 3)
        with self.assertRaises(Exception):
            build_windows(panel, ["close", "volume"], 16, 5, "average", extra.iloc[5:])

    def test_dependence_includes_search_terms_as_sources(self):
        n_stocks, n_terms = 3, 2

        class Reads:
            """Stock 0's prediction depends only on search term 1 (the last channel)."""
            def predict(self, X):
                out = np.zeros((len(X), n_stocks))
                out[:, 0] = X[:, -1, -1]
                return out

        X = np.random.default_rng(0).random((60, 8, n_stocks * 2 + n_terms)).astype(np.float32)
        share = dependence_matrix([Reads()], X, n_stocks, n_terms)

        self.assertEqual(share.shape, (3, 5))
        self.assertGreater(share[0, 4], 0.95)
        self.assertLess(share[0, 3], 0.01)

    def test_shuffling_a_useful_term_raises_the_error_but_a_useless_one_does_not(self):
        n_stocks, n_terms = 3, 2
        rng = np.random.default_rng(4)
        X = rng.random((120, 8, n_stocks * 2 + n_terms)).astype(np.float32)
        y = np.stack([X[:, -1, 6]] * n_stocks, axis=1)  # every stock's target is search term 0

        class Reads:
            def predict(self, inputs):
                return np.stack([inputs[:, -1, 6] * 0.9] * n_stocks, axis=1)  # uses term 0 (channel 6), ignores term 1

        effect = term_usefulness([Reads()], X, y, n_stocks, n_terms)

        self.assertEqual(len(effect["per_term"]), 2)
        self.assertGreater(effect["per_term"][0]["relative"], 1.0)   # error more than doubles
        self.assertEqual(effect["per_term"][0]["hurt"], 3)
        self.assertAlmostEqual(effect["per_term"][1]["relative"], 0.0, places=6)
        self.assertGreater(effect["all"]["relative"], 1.0)
        self.assertEqual((effect["samples"], effect["stocks"]), (120, 3))

    def test_trend_correlation_finds_a_term_that_predicts_the_next_week(self):
        index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=300)
        signal = np.repeat(np.random.default_rng(2).normal(0, 1, 60), 5)  # a value held for each 5-day block
        returns = np.roll(signal, 1) * 0.01  # each day's return follows the previous day's term value
        close = pd.DataFrame({"S": 100 * np.cumprod(1 + returns)}, index=index)
        extra = pd.DataFrame({"term": signal}, index=index)

        self.assertGreater(trend_correlation(close, extra)[0, 0], 0.5)

    def test_trends_run_adds_channels_and_is_compared_on_identical_days(self):
        histories = make_histories(count=4, days=600)
        with_trends, _, _, _, extras = evaluate_joint(
            histories, settings(ensemble_members=2, trends=self.trends_settings(use=True)), 16, 3,
        )
        events = []
        without, _, _, _, light = evaluate_joint(
            histories, settings(ensemble_members=2, trends=self.trends_settings(use=False)), 16, 3,
            events.append, phase="baseline", full=False,
        )

        dependence = extras["dependence"]
        self.assertEqual(dependence["terms"], ["recession", "inflation"])
        self.assertEqual(np.array(dependence["share"]).shape, (4, 4 + 2))
        self.assertEqual(np.array(dependence["trend_correlation"]).shape, (4, 2))
        self.assertEqual(len(dependence["term_effect"]["per_term"]), 2)
        self.assertEqual(dependence["term_effect"]["stocks"], 4)
        self.assertAlmostEqual(sum(dependence["share"][0]), 1.0, places=2)
        self.assertEqual(extras["trends"]["terms"], ["recession", "inflation"])
        # both arms are trimmed to the same days, so they are graded on the same windows
        self.assertEqual(with_trends[0]["training_samples"], without[0]["training_samples"])
        self.assertEqual(with_trends[0]["test_samples"], without[0]["test_samples"])
        self.assertTrue(all(event["phase"] == "baseline" for event in events if "phase" in event))
        self.assertFalse(any(event["type"] == "partial" for event in events))
        self.assertIsNone(light["dependence"])

    def test_unusable_trend_terms_stop_the_run_with_a_clear_message(self):
        settings_with_flat = settings(trends={"weekly": pd.DataFrame({"flat": 0.0}, index=pd.date_range("2023-01-01", periods=190, freq="7D")),
                                              "terms": ["flat"], "use": True})
        with self.assertRaises(Exception) as caught:
            evaluate_joint(make_histories(count=3, days=600), settings_with_flat, 16, 3)
        self.assertIn("usable data", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
