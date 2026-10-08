from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import pandas as pd


CACHE_PATH = Path(__file__).resolve().parent / "data" / "market_data.sqlite3"
HISTORY_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


class PriceHistoryCache:
    """Persist daily Yahoo Finance bars locally in a small SQLite database."""

    def __init__(self, path=CACHE_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS price_history (
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume REAL,
                    PRIMARY KEY (ticker, date)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS fetch_log (
                    ticker TEXT PRIMARY KEY,
                    fetched_at TEXT NOT NULL,
                    requested_from TEXT
                )
                """
            )

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def load(self, ticker):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT date, open, high, low, close, volume
                FROM price_history WHERE ticker = ? ORDER BY date
                """,
                (ticker,),
            ).fetchall()

        if not rows:
            return pd.DataFrame(columns=HISTORY_COLUMNS)
        history = pd.DataFrame(rows, columns=("Date", *HISTORY_COLUMNS))
        history["Date"] = pd.to_datetime(history["Date"])
        return history.set_index("Date")

    def save(self, ticker, history):
        if history is None or history.empty:
            return

        rows = []
        for date, values in history.iterrows():
            day = pd.Timestamp(date).strftime("%Y-%m-%d")
            row = [ticker, day]
            for column in HISTORY_COLUMNS:
                value = values[column] if column in values else None
                row.append(None if pd.isna(value) else float(value))
            rows.append(tuple(row))

        with self._connection() as connection:
            connection.executemany(
                """
                INSERT INTO price_history (ticker, date, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, date) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume
                """,
                rows,
            )

    def record_fetch(self, ticker, requested_from=None):
        """Remember when Yahoo was last asked for this ticker, and how far back."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO fetch_log (ticker, fetched_at, requested_from) VALUES (?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    fetched_at = excluded.fetched_at,
                    requested_from = CASE
                        WHEN excluded.requested_from IS NULL THEN fetch_log.requested_from
                        WHEN fetch_log.requested_from IS NULL THEN excluded.requested_from
                        ELSE MIN(fetch_log.requested_from, excluded.requested_from)
                    END
                """,
                (ticker, now, requested_from),
            )

    def coverage(self, tickers):
        """Per ticker: saved row count, first/last date, last Yahoo fetch time and earliest requested date."""
        if not tickers:
            return {}
        placeholders = ", ".join("?" for _ in tickers)
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT ticker, COUNT(*), MIN(date), MAX(date) FROM price_history
                WHERE ticker IN ({placeholders}) GROUP BY ticker
                """,
                tuple(tickers),
            ).fetchall()
            logs = connection.execute(
                f"SELECT ticker, fetched_at, requested_from FROM fetch_log WHERE ticker IN ({placeholders})",
                tuple(tickers),
            ).fetchall()
        coverage = {
            ticker: {"rows": count, "first_date": first, "last_date": last, "fetched_at": None, "requested_from": None}
            for ticker, count, first, last in rows
        }
        for ticker, fetched_at, requested_from in logs:
            if ticker in coverage:
                coverage[ticker]["fetched_at"] = fetched_at
                coverage[ticker]["requested_from"] = requested_from
        return coverage

    def summary(self):
        with self._connection() as connection:
            tickers, rows, latest_date = connection.execute(
                """
                SELECT COUNT(DISTINCT ticker), COUNT(*), MAX(date)
                FROM price_history
                """
            ).fetchone()
        return {"tickers": tickers, "rows": rows, "latest_date": latest_date}


price_history_cache = PriceHistoryCache()
