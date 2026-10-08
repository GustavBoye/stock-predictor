import tempfile
import unittest
from pathlib import Path

import pandas as pd

from data_cache import PriceHistoryCache


class PriceHistoryCacheTests(unittest.TestCase):
    def test_saved_history_survives_cache_recreation_and_upserts(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "prices.sqlite3"
            cache = PriceHistoryCache(cache_path)
            first = pd.DataFrame(
                {
                    "Open": [10.0, 11.0],
                    "High": [12.0, 13.0],
                    "Low": [9.0, 10.0],
                    "Close": [11.0, 12.0],
                    "Volume": [1000.0, 1100.0],
                },
                index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
            )
            cache.save("TEST", first)

            update = pd.DataFrame(
                {
                    "Open": [11.0, 12.0],
                    "High": [13.0, 14.0],
                    "Low": [10.0, 11.0],
                    "Close": [12.5, 13.0],
                    "Volume": [1200.0, 1300.0],
                },
                index=pd.to_datetime(["2025-01-03", "2025-01-06"]),
            )
            cache.save("TEST", update)

            restored = PriceHistoryCache(cache_path)
            history = restored.load("TEST")
            summary = restored.summary()

            self.assertEqual(len(history), 3)
            self.assertEqual(history.loc["2025-01-03", "Close"], 12.5)
            self.assertEqual(summary, {
                "tickers": 1,
                "rows": 3,
                "latest_date": "2025-01-06",
            })


if __name__ == "__main__":
    unittest.main()
