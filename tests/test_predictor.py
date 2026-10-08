import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from predictor import (
    evaluate_backtest,
    fetch_history,
    fit_and_predict,
    make_features,
    make_targets,
    train_final_ensemble,
)


class PredictorTests(unittest.TestCase):
    def test_targets_use_the_mean_of_future_closes(self):
        close = pd.Series([10.0, 20.0, 30.0, 40.0])

        targets = make_targets(close, horizon=2)

        self.assertAlmostEqual(targets.iloc[0], 1.5)
        self.assertAlmostEqual(targets.iloc[1], 0.75)
        self.assertTrue(targets.iloc[2:].isna().all())

    def test_targets_can_use_the_final_future_close(self):
        close = pd.Series([10.0, 20.0, 30.0, 40.0])

        targets = make_targets(close, horizon=2, target_type="final")

        self.assertAlmostEqual(targets.iloc[0], 2.0)
        self.assertAlmostEqual(targets.iloc[1], 1.0)
        self.assertTrue(targets.iloc[2:].isna().all())

    def test_features_are_finite_after_warmup(self):
        close = pd.Series(np.linspace(20, 40, 120) + np.sin(np.arange(120)))
        history = pd.DataFrame({
            "Close": close,
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Volume": np.linspace(100_000, 200_000, len(close)),
        })

        features = make_features(history).dropna()

        self.assertGreater(len(features), 0)
        self.assertTrue(np.isfinite(features.to_numpy()).all())
        self.assertIn("rsi_14", features.columns)
        self.assertIn("macd_histogram", features.columns)

    def test_model_returns_finite_forecast_and_holdout_error(self):
        steps = np.arange(300)
        close = 40 + steps * 0.06 + np.sin(steps / 5) * 1.5
        history = pd.DataFrame({
            "Close": close,
            "Open": close * (1 + np.sin(steps) * 0.002),
            "High": close * 1.012,
            "Low": close * 0.988,
            "Volume": 100_000 + steps * 100,
        })

        predicted_change, validation_mae, sample_count, prediction_spread, validation_spread = fit_and_predict(
            history, horizon=5
        )

        self.assertTrue(np.isfinite(predicted_change))
        self.assertTrue(np.isfinite(validation_mae))
        self.assertTrue(np.isfinite(prediction_spread))
        self.assertTrue(np.isfinite(validation_spread))
        self.assertGreater(sample_count, 80)

    def test_configurable_extra_trees_and_price_action_model_runs(self):
        steps = np.arange(300)
        close = 40 + steps * 0.06 + np.sin(steps / 5) * 1.5
        history = pd.DataFrame({
            "Close": close,
            "Open": close * (1 + np.sin(steps) * 0.002),
            "High": close * 1.012,
            "Low": close * 0.988,
            "Volume": 100_000 + steps * 100,
        })

        predicted_change, validation_mae, sample_count, _, _ = fit_and_predict(
            history,
            horizon=5,
            model_type="extra_trees",
            target_type="final",
            feature_profile="price_action",
            n_estimators=50,
            max_depth=4,
            validation_fraction=0.3,
        )

        self.assertTrue(np.isfinite(predicted_change))
        self.assertTrue(np.isfinite(validation_mae))
        self.assertGreater(sample_count, 80)

    def test_ensemble_members_receive_independent_random_holdouts(self):
        steps = np.arange(300)
        close = 40 + steps * 0.06 + np.sin(steps / 5) * 1.5
        history = pd.DataFrame(
            {
                "Close": close,
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Volume": 100_000 + steps,
            },
            index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(steps)),
        )

        with patch("predictor.train_test_split", wraps=train_test_split) as split:
            output = fit_and_predict(
                history,
                horizon=5,
                context_window=16,
                ensemble_members=3,
                validation_fraction=0.2,
                validation_strategy="random",
            )

        self.assertEqual(split.call_count, 3)
        self.assertTrue(all(call.kwargs["random_state"] is None for call in split.call_args_list))
        self.assertEqual(len(output), 5)
        self.assertTrue(np.isfinite(output[0]))

    def test_chronological_holdout_does_not_use_random_splitter(self):
        steps = np.arange(350)
        close = 40 + steps * 0.06 + np.sin(steps / 5) * 1.5
        history = pd.DataFrame({
            "Close": close,
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Volume": 100_000 + steps,
        })

        with patch("predictor.train_test_split") as split:
            output = fit_and_predict(
                history,
                horizon=5,
                context_window=16,
                ensemble_members=2,
                validation_strategy="chronological",
            )

        split.assert_not_called()
        self.assertTrue(np.isfinite(output[0]))

    def test_multiple_context_lengths_produce_distinct_training_sample_counts(self):
        steps = np.arange(400)
        close = 40 + steps * 0.06 + np.sin(steps / 5) * 1.5
        history = pd.DataFrame({
            "Close": close,
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Volume": 100_000 + steps,
        })

        short = fit_and_predict(history, horizon=5, context_window=16)
        long = fit_and_predict(history, horizon=5, context_window=32)

        self.assertGreater(short[2], long[2])

    def test_recent_backtest_targets_are_fully_observed_and_isolated(self):
        steps = np.arange(900)
        close = 40 + steps * 0.03 + np.sin(steps / 8)
        history = pd.DataFrame(
            {
                "Close": close,
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Volume": 100_000 + steps,
            },
            index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(steps)),
        )

        result = evaluate_backtest(
            history,
            horizon=5,
            test_months=1,
            context_window=16,
            ensemble_members=2,
            validation_fraction=0.2,
        )

        self.assertGreaterEqual(pd.Timestamp(result["test_start"]), history.index[-1] - pd.DateOffset(months=1))
        final_test_anchor = history.index.get_loc(pd.Timestamp(result["test_end"]))
        self.assertLess(final_test_anchor + 5, len(history))
        self.assertGreater(result["test_samples"], 10)
        self.assertGreater(result["training_samples"], 60)
        self.assertTrue(np.isfinite(result["test_mae"]))
        self.assertTrue(np.isfinite(result["direction_accuracy"]))

    def test_default_backtest_trains_once_before_the_hidden_months(self):
        steps = np.arange(900)
        rng = np.random.default_rng(1)
        close = 40 + np.cumsum(rng.normal(0, 0.4, len(steps)))
        history = pd.DataFrame(
            {"Close": close, "Open": close, "High": close * 1.01, "Low": close * 0.99, "Volume": 100_000 + steps},
            index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(steps)),
        )
        events = []

        result = evaluate_backtest(
            history, horizon=5, test_months=3, context_window=16,
            ensemble_members=2, progress=events.append,
        )

        hidden_start = history.index[-1] - pd.DateOffset(months=3)
        self.assertEqual(result["folds"], 1)
        self.assertEqual(len(events), 2)
        self.assertGreaterEqual(pd.Timestamp(result["series"]["dates"][0]), hidden_start)
        training_end = history.index[result["training_samples"] - 1]
        self.assertLess(training_end, hidden_start)

    def test_final_ensemble_uses_all_eligible_samples(self):
        steps = np.arange(500)
        close = 40 + steps * 0.03 + np.sin(steps / 8)
        history = pd.DataFrame(
            {
                "Close": close,
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Volume": 100_000 + steps,
            },
            index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(steps)),
        )

        final = train_final_ensemble(
            history,
            horizon=5,
            context_window=16,
            ensemble_members=2,
        )
        all_samples = fit_and_predict(history, horizon=5, context_window=16)[2]

        self.assertEqual(final["training_samples"], all_samples)
        self.assertEqual(final["ensemble_members"], 2)
        self.assertTrue(np.isfinite(final["predicted_change"]))

    def test_pytorch_members_stop_early_and_walk_forward_uses_folds(self):
        steps = np.arange(900)
        rng = np.random.default_rng(0)
        close = 40 + np.cumsum(rng.normal(0, 0.5, len(steps)))
        history = pd.DataFrame(
            {"Close": close, "Open": close, "High": close * 1.01, "Low": close * 0.99, "Volume": 100_000 + steps},
            index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(steps)),
        )

        events = []
        result = evaluate_backtest(
            history, horizon=5, test_months=2, model_type="pytorch",
            context_window=10, ensemble_members=2, max_epochs=30, patience=3,
            walk_forward=True, progress=events.append,
        )
        final = train_final_ensemble(
            history, horizon=5, model_type="pytorch",
            context_window=10, ensemble_members=2, max_epochs=30, patience=3,
        )

        self.assertEqual(result["folds"], 2)
        self.assertEqual(len(events), 4)
        self.assertTrue(all(event["type"] == "member" and event["val_loss"] for event in events))
        self.assertEqual(len(events[0]["val_loss"]), len(events[0]["train_loss"]))
        self.assertEqual(len(result["fold_maes"]), 2)
        self.assertLessEqual(result["stop_epoch"], 30)
        self.assertTrue(np.isfinite(result["test_mae"]))
        self.assertTrue(np.isfinite(final["predicted_change"]))
        self.assertGreaterEqual(final["stop_epoch"], 1)

    def test_cached_history_is_used_without_a_yahoo_request(self):
        steps = np.arange(500)
        close = 40 + steps * 0.06
        history = pd.DataFrame(
            {
                "Close": close,
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Volume": 100_000 + steps,
            },
            index=pd.date_range(end=pd.Timestamp.today().normalize(), periods=500, freq="B"),
        )
        with patch("predictor.price_history_cache") as cache:
            cache.load.return_value = history
            with patch("predictor.yf.Ticker") as yahoo_ticker:
                restored = fetch_history("TEST", "1y")

        self.assertFalse(restored.empty)
        yahoo_ticker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
