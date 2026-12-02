from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import os
import re
import threading
import time
import uuid

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from data_cache import price_history_cache
from joint_model import (
    DEFAULT_ARCHITECTURE,
    DEFAULT_TRAINING,
    FIELDS,
    Cancelled,
    evaluate_joint,
    summarize_network,
    train_final_joint,
    training_threads,
)
from predictor import HISTORY_YEARS, ForecastError, fetch_history
from trends import (
    DEFAULT_TERMS, TERM_GROUPS, fetch_missing, low_volume, normalize_terms, term_states, trends_cache, weekly_features,
)

app = Flask(__name__)

DEFAULT_TICKERS = list(dict.fromkeys([
    "FCX", "RIO", "TECK", "IAG", "DRD", "NEM", "GLD", "AEM", "PAAS", "AU",
    "KGC", "WPM", "AG", "NG", "HMY", "VGZ", "GMAB", "NMM", "CSIQ", "CSCO",
    "FSM", "OR", "PYPL", "HGBL", "EW", "BVN", "RGLD", "SEDG", "FSLR", "ENPH",
    "JKS", "RUN", "NEE", "CWEN", "LNTH", "CHKP", "PANW", "AZN", "ELTK", "MSFT",
    "NVDA", "AMD", "INTC", "GOOG", "META", "TSM", "INTU", "UMC", "MU", "ORCL",
    "ASML", "DELL", "TXN", "QRVO", "BIDU", "SMCI", "TSLA", "ALB", "LTBR", "CAT",
    "BWXT", "BA", "SIEGY", "SQM", "MA", "MCD", "AVXL", "SRTS", "HDSN", "CCJ",
    "AMZN", "WELL", "MPLX", "TSE", "ELD", "UTHR", "ABT", "JNJ", "BABA", "JPM",
    "SB", "TER", "ARKQ", "BLX", "NRG", "LIT", "FLXS", "BAESY", "STE", "IBM",
    "KO", "PEP", "GS", "V", "LC", "SSB", "RYAAY", "GFI", "MOH", "CNC", "EGO",
    "NVS", "PODD", "EL", "WSM", "WMT", "BLK", "XOM", "LLY", "AAPL", "UNH",
    "PG", "WLKP", "IBRX", "AVGO", "NFLX", "GILD", "CGAU",
]))
ALLOWED_HORIZONS = {5, 10, 20, 32, 60}
ALLOWED_PERIODS = {"1y", "2y", "5y", "10y"}
ALLOWED_TARGETS = {"average", "final"}
ALLOWED_VALIDATION = {0.1, 0.2, 0.3, 0.35}
ALLOWED_EPOCHS = {30, 60, 100, 200, 300, 500, 1000}
ALLOWED_PATIENCE = {4, 8, 16, 32}
ALLOWED_SKIP_THRESHOLDS = {0.0, 1.0, 0.99, 0.98, 0.97, 0.96, 0.95}
ALLOWED_SKIP_EPOCHS = {5, 10, 16, 24}
ALLOWED_BATCH_SIZES = {6, 16, 32, 64}
ALLOWED_LEARNING_RATES = {0.0003, 0.001, 0.003}
ALLOWED_TEST_MONTHS = {1, 2, 3, 4, 5}
ALLOWED_CONV_WIDTHS = {0, 16, 32, 64, 128}
ALLOWED_KERNELS = {3, 5, 7}
ALLOWED_STRIDES = {1, 2}
MAX_CONTEXT_VARIANTS = 5
MAX_ENSEMBLE_MEMBERS = 20
MAX_TICKERS = 150
STALE_AFTER_HOURS = 2
TICKER_PATTERN = re.compile(r"^[A-Z0-9^][A-Z0-9.^=-]{0,14}$")


# ---------------------------------------------------------------- request parsing

def parse_tickers(payload):
    raw_tickers = payload.get("tickers")
    if isinstance(raw_tickers, str):
        requested_tickers = raw_tickers.split(",")
    elif isinstance(raw_tickers, list) and all(isinstance(item, str) for item in raw_tickers):
        requested_tickers = raw_tickers
    else:
        raise ValueError("Tickers must be a comma-separated string or a list of symbols.")

    tickers = list(dict.fromkeys(item.strip().upper() for item in requested_tickers if item.strip()))
    if not tickers:
        raise ValueError("Enter at least one ticker symbol.")
    if len(tickers) > MAX_TICKERS:
        raise ValueError(f"Choose no more than {MAX_TICKERS} tickers per run.")
    invalid_tickers = [ticker for ticker in tickers if not TICKER_PATTERN.fullmatch(ticker)]
    if invalid_tickers:
        raise ValueError(f"Invalid ticker symbol(s): {', '.join(invalid_tickers)}")
    return tickers


def parse_period(payload):
    period = payload.get("period", "5y")
    if not isinstance(period, str) or period not in ALLOWED_PERIODS:
        raise ValueError("Choose a supported history period.")
    return period


def _number(payload, key, default, cast=float):
    value = payload.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number.")
    try:
        return cast(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number.") from None


def _range(payload, key, default, lowest, highest, cast=float):
    value = payload.get(key, list(default))
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{key} must be a [min, max] pair.")
    try:
        low, high = cast(value[0]), cast(value[1])
    except (TypeError, ValueError):
        raise ValueError(f"{key} must contain numbers.") from None
    if not lowest <= low <= high <= highest:
        raise ValueError(f"{key} must satisfy {lowest} ≤ min ≤ max ≤ {highest}.")
    return (low, high)


def parse_model_options(payload):
    """Settings for the joint multi-stock ensemble."""
    horizon = _number(payload, "horizon", 32, int)
    if horizon not in ALLOWED_HORIZONS:
        raise ValueError("Choose a supported forecast horizon.")
    target_type = payload.get("target_type", "average")
    if target_type not in ALLOWED_TARGETS:
        raise ValueError("Choose a supported forecast target.")

    raw_members = payload.get("ensemble_members", 5)
    if isinstance(raw_members, bool) or not str(raw_members).isdigit():
        raise ValueError("Ensemble size must be a whole number of models.")
    ensemble_members = int(raw_members)
    if not 1 <= ensemble_members <= MAX_ENSEMBLE_MEMBERS:
        raise ValueError(f"Choose between 1 and {MAX_ENSEMBLE_MEMBERS} ensemble members.")

    raw_windows = payload.get("context_windows", [32])
    if isinstance(raw_windows, str):
        raw_windows = raw_windows.split(",")
    if not isinstance(raw_windows, list) or any(not str(value).strip().isdigit() for value in raw_windows):
        raise ValueError("Context windows must be whole numbers of trading days.")
    context_windows = list(dict.fromkeys(int(value) for value in raw_windows))
    if not context_windows or len(context_windows) > MAX_CONTEXT_VARIANTS:
        raise ValueError(f"Choose between 1 and {MAX_CONTEXT_VARIANTS} context windows.")
    if any(window < 8 or window > 120 for window in context_windows):
        raise ValueError("Context windows must be between 8 and 120 trading days.")

    fields = payload.get("fields", list(FIELDS))
    if not isinstance(fields, list) or not set(fields) <= set(FIELDS):
        raise ValueError("Input fields must be among close, volume, high and low.")
    fields = ["close", *[name for name in FIELDS if name in fields and name != "close"]]

    training = {
        "validation_fraction": _number(payload, "validation_fraction", DEFAULT_TRAINING["validation_fraction"]),
        "max_epochs": _number(payload, "max_epochs", DEFAULT_TRAINING["max_epochs"], int),
        "patience": _number(payload, "patience", DEFAULT_TRAINING["patience"], int),
        "batch_size": _number(payload, "batch_size", DEFAULT_TRAINING["batch_size"], int),
        "learning_rate": _number(payload, "learning_rate", DEFAULT_TRAINING["learning_rate"]),
        "augment_inverted": payload.get("augment_inverted", DEFAULT_TRAINING["augment_inverted"]),
        "skip_threshold": _number(payload, "skip_threshold", 0.0),
        "skip_after_epochs": _number(payload, "skip_after_epochs", 10, int),
    }
    if training["skip_threshold"] not in ALLOWED_SKIP_THRESHOLDS:
        raise ValueError("Choose a supported auto-skip limit.")
    if training["skip_after_epochs"] not in ALLOWED_SKIP_EPOCHS:
        raise ValueError("Choose a supported number of epochs before auto-skip applies.")
    if training["validation_fraction"] not in ALLOWED_VALIDATION:
        raise ValueError("Choose a supported validation split.")
    if training["max_epochs"] not in ALLOWED_EPOCHS:
        raise ValueError("Choose a supported maximum number of epochs.")
    if training["patience"] not in ALLOWED_PATIENCE:
        raise ValueError("Choose a supported early-stopping patience.")
    if training["batch_size"] not in ALLOWED_BATCH_SIZES:
        raise ValueError("Choose a supported batch size.")
    if training["learning_rate"] not in ALLOWED_LEARNING_RATES:
        raise ValueError("Choose a supported learning rate.")
    if not isinstance(training["augment_inverted"], bool):
        raise ValueError("The mirrored-data setting must be true or false.")

    randomize = payload.get("randomize_architecture", True)
    if not isinstance(randomize, bool):
        raise ValueError("The randomize-architecture setting must be true or false.")
    architecture = {
        "spatial_dropout": _range(payload, "spatial_dropout", DEFAULT_ARCHITECTURE["spatial_dropout"], 0.0, 0.95),
        "dropout": _range(payload, "dropout", DEFAULT_ARCHITECTURE["dropout"], 0.0, 0.9),
        "conv_blocks": _range(payload, "conv_blocks", DEFAULT_ARCHITECTURE["conv_blocks"], 1, 5, int),
        "dense_units": _range(payload, "dense_units", DEFAULT_ARCHITECTURE["dense_units"], 4, 256, int),
        "randomize": randomize,
        "conv_width": _number(payload, "conv_width", 0, int),
        "kernel_size": _number(payload, "kernel_size", 3, int),
        "stride": _number(payload, "stride", 2, int),
        "input_dropout_enabled": payload.get("input_dropout_enabled", True),
    }
    if architecture["conv_width"] not in ALLOWED_CONV_WIDTHS:
        raise ValueError("Choose a supported convolution width.")
    if architecture["kernel_size"] not in ALLOWED_KERNELS:
        raise ValueError("Choose a kernel size of 3, 5 or 7.")
    if architecture["stride"] not in ALLOWED_STRIDES:
        raise ValueError("Choose a stride of 1 or 2.")
    if not isinstance(architecture["input_dropout_enabled"], bool):
        raise ValueError("The input-dropout setting must be true or false.")

    refresh_data = payload.get("refresh_data", False)
    if not isinstance(refresh_data, bool):
        raise ValueError("The refresh-data setting must be true or false.")

    trends_enabled = payload.get("trends_enabled", False)
    trends_compare = payload.get("trends_compare", True)
    if not isinstance(trends_enabled, bool) or not isinstance(trends_compare, bool):
        raise ValueError("The Google Trends switches must be true or false.")
    trend_terms = []
    if trends_enabled:
        trend_terms = normalize_terms(payload.get("trend_terms", DEFAULT_TERMS))
        if not trend_terms:
            raise ValueError("Add at least one Google Trends search term, or switch Google Trends off in Step 1.")

    return {
        "trends": {"enabled": trends_enabled, "terms": trend_terms, "compare": trends_compare and trends_enabled},
        "period": parse_period(payload),
        "horizon": horizon,
        "target_type": target_type,
        "ensemble_members": ensemble_members,
        "context_windows": context_windows,
        "fields": fields,
        "training": training,
        "architecture": architecture,
        "refresh_data": refresh_data,
    }


def cpu_busy_percent():
    """Machine-wide CPU use over a short sample, or None if it cannot be read."""
    try:
        import psutil
        return float(psutil.cpu_percent(interval=0.4))
    except Exception:
        return None


@app.post("/api/model/summary")
def model_summary():
    """Exact shape/parameters of the configured network, and optionally a measured speed."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with the model settings."), 400
    try:
        options = parse_model_options(payload)
        channels = _number(payload, "channels", 0, int)
        outputs = _number(payload, "outputs", 0, int)
        steps = options["context_windows"][0]
        if not 2 <= channels <= 2000 or not 2 <= outputs <= 400:
            raise ValueError("Needs at least two stocks with saved data.")
        show = payload.get("show", "middle")
        if show not in {"middle", "random"}:
            raise ValueError("show must be 'middle' or 'random'.")
        measure = payload.get("measure", False)
        if not isinstance(measure, bool):
            raise ValueError("measure must be true or false.")
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    busy = cpu_busy_percent() if measure else None
    summary = summarize_network(
        channels, steps, outputs, options["architecture"], show,
        {"batch_size": options["training"]["batch_size"]} if measure else None,
    )
    summary["cpu_busy_percent"] = busy
    summary["cpu_threads"] = training_threads()
    return jsonify(summary)


def run_for_tickers(tickers, operation):
    results = []
    failures = []
    with ThreadPoolExecutor(max_workers=min(4, len(tickers))) as executor:
        futures = {executor.submit(operation, ticker): ticker for ticker in tickers}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                results.extend(future.result())
            except (ForecastError, ValueError) as exc:
                failures.append({"ticker": ticker, "error": str(exc)})
            except Exception:
                app.logger.exception("Unexpected workflow failure for %s", ticker)
                failures.append({
                    "ticker": ticker,
                    "error": "An unexpected error occurred while processing this ticker.",
                })
    return results, failures


# ---------------------------------------------------------------- pages and data

@app.get("/")
def dashboard():
    return render_template("index.html", tickers=DEFAULT_TICKERS, trend_terms=DEFAULT_TERMS, term_groups=TERM_GROUPS)


@app.get("/api/cache")
def cache_status():
    return jsonify(price_history_cache.summary())


def _period_cutoff(period):
    return date.today() - timedelta(days=365 * HISTORY_YEARS[period])


@app.get("/api/data/status")
def data_status():
    """What is already saved locally for these tickers, and how fresh it is (no Yahoo calls)."""
    try:
        tickers = parse_tickers({"tickers": request.args.get("tickers", "")})
        period = parse_period({"period": request.args.get("period", "5y")})
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    cutoff = _period_cutoff(period)
    coverage = price_history_cache.coverage(tickers)
    now = datetime.now(timezone.utc)
    items, missing = [], []
    for ticker in tickers:
        info = coverage.get(ticker)
        if not info:
            missing.append(ticker)
            continue
        first = date.fromisoformat(info["first_date"])
        requested = info["requested_from"]
        complete = first <= cutoff + timedelta(days=7) or (
            requested is not None and date.fromisoformat(requested) <= cutoff + timedelta(days=3)
        )
        age_hours = None
        if info["fetched_at"]:
            age_hours = (now - datetime.fromisoformat(info["fetched_at"])).total_seconds() / 3600
        items.append({
            "ticker": ticker,
            "rows": info["rows"],
            "first_date": info["first_date"],
            "data_as_of": info["last_date"],
            "fetched_at": info["fetched_at"],
            "age_hours": age_hours,
            "covers_period": complete,
        })
    known_ages = [item["age_hours"] for item in items if item["age_hours"] is not None]
    return jsonify(
        results=items,
        missing=missing,
        period=period,
        oldest_fetch_hours=max(known_ages) if known_ages else None,
        unknown_age=sum(item["age_hours"] is None for item in items),
        stale_after_hours=STALE_AFTER_HOURS,
        cache=price_history_cache.summary(),
    )


def _quality_checks(history):
    checks = []
    values = history[["Open", "High", "Low", "Close", "Volume"]]
    missing = int(values.isna().sum().sum())
    checks.append({"label": "No missing values", "ok": missing == 0,
                   "detail": "Every day has open, high, low, close and volume." if not missing
                   else f"{missing} empty values found."})
    gaps = history.index.to_series().diff().dt.days.dropna()
    largest = int(gaps.max()) if len(gaps) else 0
    checks.append({"label": "No long gaps between trading days", "ok": largest <= 5,
                   "detail": f"Largest gap: {largest} calendar days" + (
                       f" (ending {gaps.idxmax():%Y-%m-%d})." if largest > 5 else ".")})
    close = history["Close"]
    moves = close.pct_change().abs()
    jumps = moves[moves > 0.4]
    checks.append({"label": "No suspicious one-day jumps (>40%)", "ok": jumps.empty,
                   "detail": "None found." if jumps.empty else "On " + ", ".join(
                       f"{day:%Y-%m-%d} ({move:.0%})" for day, move in jumps.head(3).items()) + "."})
    inconsistent = int(((history["High"] < history["Low"]) | (close > history["High"] * 1.001)
                        | (close < history["Low"] * 0.999)).sum())
    checks.append({"label": "Close lies between low and high", "ok": inconsistent == 0,
                   "detail": "All days consistent." if not inconsistent else f"{inconsistent} days look inconsistent."})
    zero_volume = int((history["Volume"] <= 0).sum())
    checks.append({"label": "Volume recorded every day", "ok": zero_volume <= 3,
                   "detail": "No zero-volume days." if not zero_volume else f"{zero_volume} days with zero volume."})
    behind = int(np.busday_count(history.index[-1].date(), date.today()))
    checks.append({"label": "Up to date", "ok": behind <= 3,
                   "detail": f"Last price {history.index[-1]:%Y-%m-%d} ({behind} trading day{'s' if behind != 1 else ''} ago)."})
    return checks


@app.get("/api/data/history/<ticker>")
def data_history(ticker):
    """Saved daily bars for one ticker plus simple data-quality checks, for the preview panel."""
    try:
        ticker = parse_tickers({"tickers": [ticker]})[0]
        period = parse_period({"period": request.args.get("period", "5y")})
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    history = price_history_cache.load(ticker)
    if history.empty:
        return jsonify(error=f"No saved data for {ticker}. Fetch it first."), 404
    history = history.loc[history.index >= pd.Timestamp(_period_cutoff(period))].sort_index()
    if history.empty:
        return jsonify(error=f"No saved data for {ticker} in the selected period."), 404
    tail = history.tail(8).iloc[::-1]
    return jsonify(
        ticker=ticker,
        dates=[day.strftime("%Y-%m-%d") for day in history.index],
        close=[round(float(value), 4) for value in history["Close"]],
        high=[round(float(value), 4) for value in history["High"]],
        low=[round(float(value), 4) for value in history["Low"]],
        volume=[float(value) for value in history["Volume"].fillna(0)],
        checks=_quality_checks(history),
        recent=[{
            "date": day.strftime("%Y-%m-%d"),
            **{column.lower(): None if pd.isna(row[column]) else round(float(row[column]), 4)
               for column in ("Open", "High", "Low", "Close", "Volume")},
        } for day, row in tail.iterrows()],
    )


@app.post("/api/fetch")
def fetch_market_data():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with ticker symbols and data settings."), 400
    try:
        tickers = parse_tickers(payload)
        period = parse_period(payload)
        refresh_data = payload.get("refresh_data", False)
        if not isinstance(refresh_data, bool):
            raise ValueError("The refresh-data setting must be true or false.")
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    def fetch_one(ticker):
        history = fetch_history(ticker, period, refresh_data)
        return [{
            "ticker": ticker,
            "rows": len(history),
            "first_date": history.index[0].strftime("%Y-%m-%d"),
            "data_as_of": history.index[-1].strftime("%Y-%m-%d"),
        }]

    results, failures = run_for_tickers(tickers, fetch_one)
    return jsonify(
        results=results,
        failures=failures,
        requested=len(tickers),
        period=period,
        cache=price_history_cache.summary(),
    )


# ---------------------------------------------------------------- joint-model jobs

def load_histories(tickers, options, emit):
    """Read every ticker's saved history (fetching only what is missing)."""
    histories, failures = {}, []
    for ticker in tickers:
        try:
            histories[ticker] = fetch_history(ticker, options["period"], options["refresh_data"])
        except (ForecastError, ValueError) as exc:
            failures.append({"ticker": ticker, "error": str(exc)})
    emit({"type": "data_ready", "stocks": len(histories), "failed": len(failures)})
    return histories, failures


def evaluation_payload(tickers, options, test_months, results, failures, members=None, trends_info=None, baseline=None):
    return {
        "results": sorted(results, key=lambda item: (item["ticker"], item["context_window"])),
        "failures": failures,
        "members": members or [],
        "requested": len(tickers),
        "horizon": options["horizon"],
        "period": options["period"],
        "test_months": test_months,
        "context_windows": options["context_windows"],
        "ensemble_members": options["ensemble_members"],
        "target_type": options["target_type"],
        "trends": trends_info,
        "baseline": baseline or [],
    }


def final_payload(tickers, options, results, failures, members=None, trends_info=None):
    return {
        "results": sorted(results, key=lambda item: (item["ticker"], item["context_window"])),
        "failures": failures,
        "members": members or [],
        "requested": len(tickers),
        "horizon": options["horizon"],
        "context_windows": options["context_windows"],
        "ensemble_members": options["ensemble_members"],
        "trends": trends_info,
        "cache": price_history_cache.summary(),
    }


def trends_inputs(options, use=True):
    """The saved weekly Google Trends series for the selected terms, or None when Trends is off."""
    trends = options["trends"]
    if not trends["enabled"]:
        return None
    weekly = trends_cache.load(trends["terms"])
    missing = [term for term in trends["terms"] if term not in weekly.columns]
    if missing:
        shown = ", ".join(f"“{term}”" for term in missing[:5]) + ("…" if len(missing) > 5 else "")
        raise ForecastError(f"Google Trends data is missing for {shown}. Fetch the search terms in Step 1 first.")
    return {"weekly": weekly, "terms": trends["terms"], "use": use}


def _light(results):
    keys = ("ticker", "context_window", "test_mae", "baseline_mae", "direction_accuracy", "test_samples")
    return [{key: item[key] for key in keys} for item in results]


def _with_partial_response(emit, finished_results, build_response, finished_members=()):
    """Wrap ``emit`` so a ``partial`` event carries a complete response: finished windows + this window so far."""
    def wrapped(event):
        if event["type"] == "partial":
            fields = {key: value for key, value in event.items() if key not in ("results", "subsets")}
            members = list(finished_members)
            if "subsets" in event:
                members.append({"context_window": event["context_window"], "subsets": event["subsets"]})
            event = {**fields, "response": build_response(finished_results + event["results"], members)}
        emit(event)
    return wrapped


def run_evaluation_job(tickers, options, test_months, emit, control=None):
    histories, failures = load_histories(tickers, options, emit)
    inputs = trends_inputs(options)
    compare = bool(inputs) and options["trends"]["compare"]
    results, members, baseline, excluded_all = [], [], [], {}
    trend_report = None
    for context_window in options["context_windows"]:
        window_emit = _with_partial_response(
            emit, results,
            lambda partial, so_far: evaluation_payload(tickers, options, test_months, partial, failures, so_far),
            members,
        )
        settings = {**options, "control": control, "trends": inputs}
        window_results, excluded, info, skipped, extras = evaluate_joint(
            histories, settings, context_window, test_months, window_emit,
        )
        excluded_all.update(excluded)
        results.extend(window_results)
        trend_report = extras.get("trends") or trend_report
        members.append({
            "context_window": context_window, "members": info, "skipped": skipped,
            "subsets": extras["subsets"], "dependence": extras["dependence"],
        })
        for item in window_results:
            emit({
                "type": "ticker_done", "ticker": item["ticker"], "context_window": context_window,
                "test_mae": item["test_mae"], "baseline_mae": item["baseline_mae"],
                "direction_accuracy": item["direction_accuracy"], "test_samples": item["test_samples"],
            })
        if compare:
            # The same ensemble recipe on the identical days, but without the search-term channels.
            emit({"type": "comparison_start", "context_window": context_window})
            plain = {**options, "control": control, "trends": {**inputs, "use": False}}
            plain_results, _, _, _, _ = evaluate_joint(
                histories, plain, context_window, test_months, emit, phase="baseline", full=False,
            )
            baseline.extend(_light(plain_results))
    failures += [{"ticker": ticker, "error": reason} for ticker, reason in excluded_all.items()]
    info = None
    if trend_report:
        info = {**trend_report, "enabled": True, "compare": compare}
    return evaluation_payload(tickers, options, test_months, results, failures, members, info, baseline)


def run_final_job(tickers, options, emit, control=None):
    histories, failures = load_histories(tickers, options, emit)
    inputs = trends_inputs(options)
    results, members, excluded_all = [], [], {}
    trend_report = None
    for context_window in options["context_windows"]:
        window_emit = _with_partial_response(
            emit, results, lambda partial, so_far: final_payload(tickers, options, partial, failures),
        )
        settings = {**options, "control": control, "trends": inputs}
        window_results, excluded, info, skipped = train_final_joint(histories, settings, context_window, window_emit)
        excluded_all.update(excluded)
        results.extend(window_results)
        members.append({"context_window": context_window, "members": info, "skipped": skipped})
    failures += [{"ticker": ticker, "error": reason} for ticker, reason in excluded_all.items()]
    return final_payload(tickers, options, results, failures, members, {"enabled": True} if inputs else None)


JOBS = {}
JOBS_LOCK = threading.Lock()
MAX_KEPT_JOBS = 5


class JobControl:
    """Lets the training thread ask whether the user wants a member skipped or stopped early."""

    def __init__(self, job):
        self.job = job

    def pending_action(self, phase, context_window, member):
        with JOBS_LOCK:
            return self.job["actions"].get((phase, context_window, member))


def start_job(kind, work, total_networks, max_epochs):
    job = {
        "id": uuid.uuid4().hex,
        "kind": kind,
        "status": "running",
        "events": [],
        "cancelled": False,
        "started": time.time(),
        "total_networks": total_networks,
        "max_epochs": max_epochs,
        "response": None,
        "error": None,
        "actions": {},
        "partial": None,
        "partial_version": 0,
    }

    def emit(event):
        if job["cancelled"]:
            raise Cancelled("Cancelled.")
        with JOBS_LOCK:
            if event["type"] == "partial":
                # Only the latest preliminary result is kept; it is large and each one replaces the last.
                job["partial"] = {key: event[key] for key in ("members_done", "members", "context_window", "response")}
                job["partial_version"] += 1
            else:
                job["events"].append(event)

    def run():
        try:
            response = work(emit, JobControl(job))
            with JOBS_LOCK:
                job["response"] = response
                job["status"] = "finished"
        except Cancelled:
            with JOBS_LOCK:
                job["status"] = "cancelled"
        except (ForecastError, ValueError) as exc:
            with JOBS_LOCK:
                job["status"] = "error"
                job["error"] = str(exc)
        except Exception:
            app.logger.exception("%s job crashed", kind)
            with JOBS_LOCK:
                job["status"] = "error"
                job["error"] = "The run crashed on the server. Check the terminal for details."

    with JOBS_LOCK:
        JOBS[job["id"]] = job
        for old_id in list(JOBS)[:-MAX_KEPT_JOBS]:
            del JOBS[old_id]
    threading.Thread(target=run, daemon=True).start()
    return jsonify(job_id=job["id"], total_networks=total_networks, max_epochs=max_epochs)


def _job_request():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ValueError("Send a JSON object with ticker symbols and model settings.")
    return payload, parse_tickers(payload), parse_model_options(payload)


@app.post("/api/evaluate/start")
def start_evaluation():
    try:
        payload, tickers, options = _job_request()
        test_months = _number(payload, "test_months", 3, int)
        if test_months not in ALLOWED_TEST_MONTHS:
            raise ValueError("Choose a 1 to 5 month untouched test period.")
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    try:
        trends_inputs(options)
    except ForecastError as exc:
        return jsonify(error=str(exc)), 400
    total = options["ensemble_members"] * len(options["context_windows"]) * (2 if options["trends"]["compare"] else 1)
    return start_job(
        "evaluate",
        lambda emit, control: run_evaluation_job(tickers, options, test_months, emit, control),
        total, options["training"]["max_epochs"],
    )


@app.post("/api/train/start")
def start_final_training():
    try:
        _, tickers, options = _job_request()
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    try:
        trends_inputs(options)
    except ForecastError as exc:
        return jsonify(error=str(exc)), 400
    total = options["ensemble_members"] * len(options["context_windows"])
    return start_job(
        "final",
        lambda emit, control: run_final_job(tickers, options, emit, control),
        total, options["training"]["max_epochs"],
    )


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    try:
        since = max(int(request.args.get("since", 0)), 0)
        partial_since = max(int(request.args.get("partial_since", 0)), 0)
    except ValueError:
        since = partial_since = 0
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return jsonify(error="Unknown or expired run."), 404
        payload = {
            "partial_version": job["partial_version"],
            "kind": job["kind"],
            "status": job["status"],
            "events": job["events"][since:],
            "next": len(job["events"]),
            "total_networks": job["total_networks"],
            "max_epochs": job["max_epochs"],
            "elapsed": time.time() - job["started"],
            "error": job["error"],
        }
        if job["partial"] is not None and job["partial_version"] > partial_since:
            payload["partial"] = job["partial"]
        if job["status"] == "finished":
            payload["response"] = job["response"]
    return jsonify(payload)


@app.post("/api/jobs/<job_id>/cancel")
def cancel_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return jsonify(error="Unknown or expired run."), 404
        job["cancelled"] = True
    return jsonify(ok=True)


@app.get("/api/trends/status")
def trends_status():
    """Which of the chosen search terms are already saved, and how old they are (no Google requests)."""
    try:
        terms = normalize_terms(request.args.get("terms", ""))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    states = term_states(terms)
    return jsonify(
        terms=states,
        suggested=DEFAULT_TERMS,
        groups=TERM_GROUPS,
        counts={name: sum(item["state"] == name for item in states) for name in ("saved", "stale", "missing", "low_volume")},
    )


LEAD_LAG_WEEKS = 4


def _finite(values):
    return [None if pd.isna(value) else round(float(value), 4) for value in values]


@app.get("/api/trends/series")
def trends_series():
    """One saved search term for the preview charts, optionally against one stock (lead-lag correlation)."""
    try:
        terms = normalize_terms(request.args.get("term", ""))
        ticker = request.args.get("ticker")
        ticker = parse_tickers({"tickers": [ticker]})[0] if ticker else None
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    if len(terms) != 1:
        return jsonify(error="Choose one search term."), 400
    term = terms[0]
    weekly = trends_cache.load([term])
    if term not in weekly.columns:
        return jsonify(error=f"“{term}” has not been fetched yet."), 404
    series = weekly[term].dropna()
    z = weekly_features(weekly[[term]])[term]
    log = trends_cache.log([term])[term]
    fetched = datetime.fromisoformat(log["fetched_at"])
    age_days = (datetime.now(timezone.utc) - fetched).total_seconds() / 86400
    newest_available = series.index[-1] + pd.DateOffset(days=7)
    behind = (pd.Timestamp.now().normalize() - newest_available).days
    checks = [
        {"label": "Enough weeks saved", "ok": len(series) >= 200,
         "detail": f"{len(series)} weeks from {series.index[0]:%Y-%m-%d} to {series.index[-1]:%Y-%m-%d}."},
        {"label": "Enough search volume", "ok": not low_volume(series),
         "detail": "Google reports real numbers for this term." if not low_volume(series)
         else "Mostly zeros or very few distinct values, so the model ignores this term."},
        {"label": "Reasonably recent", "ok": behind <= 14,
         "detail": f"Newest complete week is usable from {newest_available:%Y-%m-%d} ({max(behind, 0)} days ago)."},
        {"label": "Fetched recently", "ok": age_days <= 7, "detail": f"Downloaded {age_days:.0f} days ago." if age_days >= 1 else "Downloaded today."},
    ]
    payload = {
        "term": term,
        "dates": [day.strftime("%Y-%m-%d") for day in series.index],
        "value": _finite(series),
        "z": _finite(z.reindex(series.index)),
        "available": [(day + pd.DateOffset(days=7)).strftime("%Y-%m-%d") for day in series.index],
        "checks": checks,
        "fetched_at": log["fetched_at"],
    }
    if ticker:
        prices = price_history_cache.load(ticker)
        if prices.empty:
            payload["stock_error"] = f"No saved prices for {ticker}."
            return jsonify(payload)
        weekly_close = prices["Close"].astype(float).resample("W-SAT").last()
        weekly_close.index = weekly_close.index - pd.DateOffset(days=6)  # label each week by its Sunday, like Google
        close = weekly_close.reindex(series.index)
        returns = weekly_close.pct_change()
        lags, correlations = [], []
        for lag in range(-LEAD_LAG_WEEKS, LEAD_LAG_WEEKS + 1):
            # lag k > 0: the search score of week t against the stock's return k weeks later
            aligned = pd.concat([z.reindex(series.index), returns.shift(-lag).reindex(series.index)], axis=1).dropna()
            lags.append(lag)
            correlations.append(None if len(aligned) < 20 else round(float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])), 3))
        overlap = pd.concat([z.reindex(series.index), returns.reindex(series.index)], axis=1).dropna()
        payload["stock"] = {
            "ticker": ticker,
            "close": _finite(close),
            "lags": lags,
            "correlation": correlations,
            "samples": int(len(overlap)),
            "noise_band": round(2 / max(len(overlap), 1) ** 0.5, 3),
        }
    return jsonify(payload)


@app.post("/api/trends/fetch")
def trends_fetch():
    """Download search terms from Google one at a time, slowly, in the background."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with the search terms."), 400
    try:
        terms = normalize_terms(payload.get("terms", []))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    refresh = payload.get("refresh", False)
    if not terms or not isinstance(refresh, bool):
        return jsonify(error="Add at least one search term first."), 400
    todo = terms if refresh else [item["term"] for item in term_states(terms) if item["state"] == "missing"]
    if not todo:
        return jsonify(error="Every term is already saved. Use Refresh to download them again."), 400
    return start_job("trends", lambda emit, control: fetch_missing(todo, emit=emit), len(todo), 0)


@app.post("/api/jobs/<job_id>/skip")
def skip_member(job_id):
    """Ask a running job to discard one ensemble member, or to end it early keeping its best weights."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with the member to skip."), 400
    try:
        context_window = _number(payload, "context_window", 0, int)
        member = _number(payload, "member", 0, int)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    action = payload.get("action", "discard")
    if payload.get("phase", "evaluate") not in {"evaluate", "baseline", "final"}:
        return jsonify(error="Unknown training phase."), 400
    if action not in {"discard", "stop"} or member < 1 or context_window < 1:
        return jsonify(error="Choose a member and an action of 'discard' or 'stop'."), 400
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return jsonify(error="Unknown or expired run."), 404
        job["actions"][(payload.get("phase", "evaluate"), context_window, member)] = action
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
