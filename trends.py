"""Google Trends as optional extra model inputs (weekly data, cached locally).

Design choices, all driven by how Google Trends data behaves:

* One request per search term. Each request is rescaled to 0-100 against its own peak, so values from
  different requests are not comparable. Fetching terms one at a time gives each the best resolution and
  needs no cross-term stitching; the model uses scale-free features, so it never needs to compare terms.
* 5 years come back as weekly points (Sunday to Saturday). A week's value is only known once the week is
  over, so it is made available from the first trading day after the week ends - never earlier - which
  keeps the future out of the training examples.
* The newest week is partial and gets revised, so it is not stored.
* Values are sampled by Google and differ slightly between fetches. Each term is fetched once and saved;
  a refresh replaces the whole term so its scale stays internally consistent.
"""

import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from data_cache import CACHE_PATH

# Starter selection: a compact mix from the groups below (this is what the list starts as).
DEFAULT_TERMS = [
    "recession", "inflation", "layoffs", "unemployment", "interest rates", "fed rate cut", "mortgage rates",
    "stock market crash", "financial crisis", "bankruptcy", "tariffs",
    "gold price", "oil price", "gas prices", "bitcoin", "housing market", "buy stocks",
    "AI", "ChatGPT", "semiconductor", "electric vehicle", "solar panels", "nuclear power", "weight loss drug",
]

# Ready-made groups for the one-click "add" buttons in Step 1, matched to what the default watchlist holds.
TERM_GROUPS = {
    "Fear & macro": {
        "description": "Worry about the economy and rates. Tends to move banks, retailers and cyclical stocks together.",
        "terms": ["recession", "inflation", "layoffs", "unemployment", "interest rates", "fed rate cut", "mortgage rates",
                  "stock market crash", "financial crisis", "bank run", "bankruptcy", "tariffs", "debt ceiling",
                  "government shutdown"],
    },
    "Markets & investing": {
        "description": "How much ordinary people are paying attention to investing. Possibly relevant to everything.",
        "terms": ["buy stocks", "stock market", "stock market today", "dividend stocks", "short selling", "margin call",
                  "earnings report", "IPO", "ETF"],
    },
    "Commodities & energy": {
        "description": "Gold, copper, oil, uranium, lithium and solar: the miners, producers and clean-energy names in your list.",
        "terms": ["gold price", "silver price", "copper price", "oil price", "gas prices", "natural gas", "uranium",
                  "lithium", "nuclear power", "solar panels", "wind energy", "electricity bill"],
    },
    "Tech & AI": {
        "description": "Semiconductors, software, AI and electric-vehicle makers (NVDA, AMD, MSFT, TSLA and friends).",
        "terms": ["AI", "ChatGPT", "artificial intelligence", "semiconductor", "chip shortage", "data center",
                  "cybersecurity", "cloud computing", "electric vehicle", "self driving", "iPhone"],
    },
    "Health & pharma": {
        "description": "Drug makers, biotech and insurers (LLY, AZN, GILD, UNH, MOH, CNC …).",
        "terms": ["weight loss drug", "Ozempic", "vaccine", "FDA approval", "cancer treatment", "clinical trial",
                  "health insurance", "medicare"],
    },
    "Consumer & travel": {
        "description": "Spending, credit and travel: restaurants, retailers, airlines and card companies.",
        "terms": ["black friday", "restaurant", "flight tickets", "hotel booking", "car prices", "used cars",
                  "student loans", "credit card debt", "rent prices"],
    },
    "Crypto": {
        "description": "Crypto interest, a proxy for risk appetite.",
        "terms": ["bitcoin", "ethereum", "crypto crash", "coinbase"],
    },
    "Housing": {
        "description": "Housing and real estate, relevant to banks and property stocks.",
        "terms": ["housing market", "home prices", "real estate", "foreclosure"],
    },
    "Geopolitics & defense": {
        "description": "Conflict and sanctions: defense, energy and commodity stocks.",
        "terms": ["war", "sanctions", "defense spending", "china taiwan", "middle east", "oil embargo"],
    },
    "Company names": {
        "description": "Searches for big names in your watchlist. Use names, not tickers: tickers like V or EL are ordinary words.",
        "terms": ["nvidia", "microsoft", "amd", "intel", "tesla", "amazon", "netflix", "instagram", "google", "boeing",
                  "paypal", "mcdonalds", "walmart", "exxon"],
    },
}
TERM_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 '&.\-]{1,49}$")
MAX_TERMS = 60
FEATURE_WINDOW_WEEKS = 26
FEATURE_MIN_WEEKS = 13
STALE_AFTER_DAYS = 7
PAUSE_SECONDS = 12
RATE_LIMIT_WAIT_SECONDS = 60


class RateLimited(Exception):
    """Google answered with HTTP 429."""


class TrendsError(Exception):
    """Trends data could not be used (missing terms, too little data, ...)."""


def normalize_terms(raw):
    """Clean a user-entered term list (string or list): trimmed, de-duplicated, validated."""
    if isinstance(raw, str):
        raw = re.split(r"[\n,;]+", raw)
    terms, seen = [], set()
    for item in raw or []:
        term = " ".join(str(item).split())
        if not term:
            continue
        if not TERM_PATTERN.fullmatch(term):
            raise ValueError(f"“{term}” is not a valid search term (2–50 letters, numbers, spaces, - ' & .).")
        if term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    if len(terms) > MAX_TERMS:
        raise ValueError(f"Use at most {MAX_TERMS} search terms (Google limits requests, so each one costs time).")
    return terms


class TrendsCache:
    """Weekly search-interest series per term, in the same SQLite file as the prices."""

    def __init__(self, path=CACHE_PATH):
        self.path = path
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS trend_weeks (
                    term TEXT NOT NULL,
                    week_start TEXT NOT NULL,
                    value REAL NOT NULL,
                    PRIMARY KEY (term, week_start)
                )
                """
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS trend_log (term TEXT PRIMARY KEY, fetched_at TEXT NOT NULL, weeks INTEGER NOT NULL)"
            )

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def replace(self, term, series):
        """Store a term's whole series, replacing anything saved before (keeps one consistent scale)."""
        key = term.lower()
        rows = [(key, pd.Timestamp(day).strftime("%Y-%m-%d"), float(value)) for day, value in series.items()]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connection() as connection:
            connection.execute("DELETE FROM trend_weeks WHERE term = ?", (key,))
            connection.executemany("INSERT INTO trend_weeks (term, week_start, value) VALUES (?, ?, ?)", rows)
            connection.execute(
                "INSERT INTO trend_log (term, fetched_at, weeks) VALUES (?, ?, ?) "
                "ON CONFLICT(term) DO UPDATE SET fetched_at = excluded.fetched_at, weeks = excluded.weeks",
                (key, now, len(rows)),
            )

    def load(self, terms):
        """Weekly values, one column per saved term (columns keep the requested spelling)."""
        keys = {term.lower(): term for term in terms}
        if not keys:
            return pd.DataFrame()
        placeholders = ", ".join("?" for _ in keys)
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT term, week_start, value FROM trend_weeks WHERE term IN ({placeholders}) ORDER BY week_start",
                tuple(keys),
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame(rows, columns=["term", "week_start", "value"])
        frame["week_start"] = pd.to_datetime(frame["week_start"])
        wide = frame.pivot(index="week_start", columns="term", values="value").sort_index()
        return wide.rename(columns=keys)

    def log(self, terms):
        keys = {term.lower(): term for term in terms}
        if not keys:
            return {}
        placeholders = ", ".join("?" for _ in keys)
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT term, fetched_at, weeks FROM trend_log WHERE term IN ({placeholders})", tuple(keys)
            ).fetchall()
        return {keys[key]: {"fetched_at": fetched, "weeks": weeks} for key, fetched, weeks in rows}


trends_cache = TrendsCache()


def low_volume(series):
    """Google reports 0 for very small search volumes, so such a series carries no information."""
    values = series.dropna()
    return len(values) < FEATURE_MIN_WEEKS + 8 or values.nunique() <= 3 or (values == 0).mean() > 0.6


def term_states(terms, cache=trends_cache, now=None):
    """Per term: saved / missing / stale / low_volume, with age, for the status table."""
    now = now or datetime.now(timezone.utc)
    log = cache.log(terms)
    weekly = cache.load(list(log))
    states = []
    for term in terms:
        entry = log.get(term)
        if not entry:
            states.append({"term": term, "state": "missing", "weeks": 0, "fetched_at": None, "age_days": None})
            continue
        age = (now - datetime.fromisoformat(entry["fetched_at"])).total_seconds() / 86400
        state = "low_volume" if term in weekly and low_volume(weekly[term]) else "stale" if age > STALE_AFTER_DAYS else "saved"
        states.append({"term": term, "state": state, "weeks": entry["weeks"], "fetched_at": entry["fetched_at"], "age_days": age})
    return states


# ------------------------------------------------------------------ fetching

def google_fetch(term):
    """Weekly interest over the last 5 years for one term (unofficial pytrends client)."""
    try:
        from pytrends.request import TrendReq
    except ImportError as exc:
        raise TrendsError("The pytrends package is not installed. Run: python -m pip install pytrends") from exc
    try:
        client = TrendReq(hl="en-US", tz=0, timeout=(5, 25))
        client.build_payload([term], timeframe="today 5-y")
        frame = client.interest_over_time()
    except Exception as exc:  # pytrends raises several kinds of errors; 429 means "slow down"
        if "429" in str(exc) or "TooManyRequests" in type(exc).__name__:
            raise RateLimited(str(exc)) from exc
        raise TrendsError(f"Google Trends did not answer: {str(exc)[:120]}") from exc
    if frame is None or frame.empty or term not in frame:
        raise TrendsError("Google Trends returned no data for this term.")
    if "isPartial" in frame:  # the newest week is incomplete and will be revised
        frame = frame[~frame["isPartial"].astype(bool)]
    return frame[term].astype(float)


def fetch_missing(terms, cache=trends_cache, fetcher=google_fetch, sleep=time.sleep, pause=PAUSE_SECONDS,
                  emit=lambda event: None):
    """Fetch each term one at a time, slowly. Stops (keeping what is saved) if Google keeps refusing.

    ``emit`` may raise to cancel; terms already saved stay saved, so a later call resumes where this stopped.
    """
    saved, failed = [], []
    limited = False
    for position, term in enumerate(terms):
        emit({"type": "trend_start", "term": term, "position": position + 1, "total": len(terms)})
        series = None
        for attempt in range(3):
            try:
                series = fetcher(term)
                break
            except RateLimited:
                if attempt == 2:
                    limited = True
                    break
                for waited in range(RATE_LIMIT_WAIT_SECONDS):
                    if waited % 5 == 0:
                        emit({"type": "trend_wait", "term": term, "seconds": RATE_LIMIT_WAIT_SECONDS - waited})
                    sleep(1)
            except TrendsError as exc:
                failed.append({"term": term, "error": str(exc)})
                break
        if limited:
            failed.append({"term": term, "error": "Google is limiting requests right now. Saved terms are kept; try again in a few minutes."})
            break
        if series is not None:
            cache.replace(term, series)
            saved.append(term)
            emit({"type": "trend_saved", "term": term, "weeks": int(len(series)), "position": position + 1, "total": len(terms)})
            if position < len(terms) - 1:
                for _ in range(int(pause)):
                    sleep(1)
        elif not any(item["term"] == term for item in failed):
            failed.append({"term": term, "error": "No data returned."})
    return {"saved": saved, "failed": failed, "stopped_by_limit": limited}


# ------------------------------------------------------------------ features and alignment

def weekly_features(weekly):
    """How unusual is this week's searching compared with the previous 26 weeks (past-only z-score)?

    Computed on the weekly series before any alignment, using only the current and earlier weeks, so a
    week's feature never depends on later weeks. The 0-100 scale of a term drops out in the z-score.
    """
    logged = np.log1p(weekly.astype(float))
    mean = logged.rolling(FEATURE_WINDOW_WEEKS, min_periods=FEATURE_MIN_WEEKS).mean()
    spread = logged.rolling(FEATURE_WINDOW_WEEKS, min_periods=FEATURE_MIN_WEEKS).std()
    z = (logged - mean) / spread.replace(0, np.nan)
    return z.clip(-5, 5)


def align_to_trading_days(features, trading_index):
    """Give each trading day the latest week that had already ended on that day.

    A week starting on Sunday ``S`` ends on Saturday; its value is available from ``S + 7 days`` (the next
    Sunday), so the first trading day that can use it is the Monday after. No value is ever used earlier.
    """
    available = features.copy()
    available.index = available.index + pd.DateOffset(days=7)
    union = available.index.union(trading_index)
    return available.reindex(union).ffill().reindex(trading_index)


def prepare_trends(weekly, trading_index, terms):
    """Aligned, scale-free features for the usable terms, trimmed to where every term has a value.

    Returns (frame, dropped) where ``dropped`` maps a term to the reason it was left out.
    """
    dropped = {}
    usable = []
    for term in terms:
        if term not in weekly.columns:
            dropped[term] = "not fetched yet"
        elif low_volume(weekly[term]):
            dropped[term] = "too little search volume (Google reports zeros)"
        else:
            usable.append(term)
    if not usable:
        raise TrendsError("None of the selected search terms has usable data. Fetch the terms in Step 1 first.")
    aligned = align_to_trading_days(weekly_features(weekly[usable]), trading_index)
    complete = aligned.dropna()
    if complete.empty:
        raise TrendsError("The Google Trends history does not overlap the stock history. Fetch the terms again.")
    return aligned.loc[complete.index[0]:], dropped
