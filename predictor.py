from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from data_cache import price_history_cache
from torch_model import TorchSequenceRegressor


class ForecastError(Exception):
    """Raised when a ticker does not have usable data for a forecast."""


HISTORY_YEARS = {"1y": 1, "2y": 2, "5y": 5, "10y": 10}


@dataclass(frozen=True)
class Forecast:
    ticker: str
    current_price: float
    predicted_change: float
    forecast_price: float
    validation_mae: float
    data_as_of: str
    training_samples: int
    context_window: int
    ensemble_members: int
    prediction_spread: float
    validation_mae_spread: float
    validation_strategy: str

    def to_dict(self):
        return {
            "ticker": self.ticker,
            "current_price": self.current_price,
            "predicted_change": self.predicted_change,
            "forecast_price": self.forecast_price,
            "validation_mae": self.validation_mae,
            "data_as_of": self.data_as_of,
            "training_samples": self.training_samples,
            "context_window": self.context_window,
            "ensemble_members": self.ensemble_members,
            "prediction_spread": self.prediction_spread,
            "validation_mae_spread": self.validation_mae_spread,
            "validation_strategy": self.validation_strategy,
        }


def make_features(history):
    """Build indicators from present and past adjusted OHLCV data only."""
    required = {"Close", "High", "Low", "Open", "Volume"}
    if not required.issubset(history.columns):
        missing = ", ".join(sorted(required.difference(history.columns)))
        raise ForecastError(f"Yahoo Finance data is missing required fields: {missing}.")

    close = history["Close"].astype(float)
    high = history["High"].astype(float)
    low = history["Low"].astype(float)
    open_price = history["Open"].astype(float)
    volume = history["Volume"].astype(float)

    features = pd.DataFrame(index=history.index)
    features["return_1d"] = close.pct_change()
    for window in (5, 10, 20, 60):
        features[f"return_{window}d"] = close.pct_change(window)
        features[f"price_vs_sma_{window}d"] = close / close.rolling(window).mean() - 1

    delta = close.diff()
    average_gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    average_loss = -delta.clip(upper=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    features["rsi_14"] = 100 - (100 / (1 + relative_strength))
    features.loc[(average_loss == 0) & (average_gain > 0), "rsi_14"] = 100
    features.loc[(average_loss == 0) & (average_gain == 0), "rsi_14"] = 50

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    features["macd"] = macd / close
    features["macd_signal"] = macd.ewm(span=9, adjust=False).mean() / close
    features["macd_histogram"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close

    middle_band = close.rolling(20).mean()
    band_width = close.rolling(20).std()
    features["bollinger_position"] = (close - middle_band) / band_width.replace(0, np.nan)
    features["volatility_20d"] = features["return_1d"].rolling(20).std()
    features["daily_range"] = (high - low) / close
    features["open_gap"] = open_price / close.shift(1) - 1
    features["volume_change"] = np.log1p(volume).diff()
    volume_average = volume.rolling(20).mean()
    features["volume_vs_sma_20d"] = volume / volume_average.replace(0, np.nan) - 1
    return features.replace([np.inf, -np.inf], np.nan)


def make_targets(close, horizon, target_type="average"):
    """Predict the average or final closing price over the next sessions."""
    future_prices = pd.concat(
        [close.shift(-offset).rename(offset) for offset in range(1, horizon + 1)],
        axis=1,
    )
    if target_type == "average":
        future_price = future_prices.mean(axis=1)
        future_price[future_prices.isna().any(axis=1)] = np.nan
    elif target_type == "final":
        future_price = close.shift(-horizon)
    else:
        raise ValueError("Target type must be 'average' or 'final'.")
    return future_price / close - 1


def fit_and_predict(
    history,
    horizon,
    model_type="random_forest",
    target_type="average",
    feature_profile="technical",
    n_estimators=100,
    max_depth=6,
    validation_fraction=0.2,
    context_window=32,
    ensemble_members=3,
    validation_strategy="random",
    max_epochs=60,
    patience=6,
    network=None,
):
    close = history["Close"].astype(float)
    features = make_features(history)
    if feature_profile == "price_action":
        feature_columns = [
            column for column in features
            if column.startswith(("return_", "price_vs_sma_"))
        ]
    elif feature_profile == "technical":
        feature_columns = list(features.columns)
    else:
        raise ValueError("Feature profile must be 'technical' or 'price_action'.")
    targets = make_targets(close, horizon, target_type)
    dataset = features.join(targets.rename("target")).dropna()

    minimum_samples = max(80, horizon * 2 + 5)
    if len(dataset) < minimum_samples:
        raise ForecastError(
            f"Only {len(dataset)} usable training rows are available; "
            f"at least {minimum_samples} are needed. Try a longer history period."
        )

    if context_window < 5 or context_window > 120:
        raise ValueError("Context windows must be between 5 and 120 trading days.")
    if ensemble_members < 1 or ensemble_members > 20:
        raise ValueError("Ensemble size must be between 1 and 20 models.")
    if validation_strategy not in {"random", "chronological"}:
        raise ValueError("Validation strategy must be 'random' or 'chronological'.")

    feature_values = dataset[feature_columns].to_numpy(dtype=float)
    targets_values = dataset["target"].to_numpy(dtype=float)
    if len(dataset) <= context_window:
        raise ForecastError(
            f"Only {len(dataset)} usable rows are available for a "
            f"{context_window}-day context window."
        )

    sequences = np.lib.stride_tricks.sliding_window_view(
        feature_values,
        window_shape=context_window,
        axis=0,
    ).transpose(0, 2, 1)
    X = np.ascontiguousarray(sequences.reshape(len(sequences), -1))
    y = targets_values[context_window - 1:]
    if len(X) != len(y):
        raise RuntimeError("Context windows and forecast targets are misaligned.")

    latest_features = features[feature_columns].iloc[-context_window:]
    if len(latest_features) != context_window or latest_features.isna().any(axis=None):
        raise ForecastError("The latest Yahoo Finance data is incomplete for the selected context window.")
    latest_sequence = latest_features.to_numpy(dtype=float).reshape(1, -1)

    _check_model_type(model_type)

    predictions = []
    validation_errors = []
    for _ in range(ensemble_members):
        indices = np.arange(len(X))
        train_indices, validation_indices = _split_indices(
            indices, validation_strategy, validation_fraction, horizon, context_window,
            "There is not enough history for a reliable chronological holdout.",
        )
        if len(train_indices) < 40 or len(validation_indices) < 20:
            raise ForecastError("There are not enough samples for the selected validation split.")

        model, validation_error, _ = _fit_member(
            model_type, X, y, train_indices, validation_indices,
            context_window, n_estimators, max_depth, max_epochs, patience, network,
        )
        validation_errors.append(validation_error)
        predictions.append(float(model.predict(latest_sequence)[0]))

    predicted_change = float(np.mean(predictions))
    validation_mae = float(np.mean(validation_errors))
    return predicted_change, validation_mae, len(X), float(np.std(predictions)), float(np.std(validation_errors))


def _build_sequences(history, horizon, target_type, feature_profile, context_window):
    features = make_features(history)
    if feature_profile == "price_action":
        feature_columns = [
            column for column in features
            if column.startswith(("return_", "price_vs_sma_"))
        ]
    elif feature_profile == "technical":
        feature_columns = list(features.columns)
    else:
        raise ValueError("Feature profile must be 'technical' or 'price_action'.")

    dataset = features.join(make_targets(history["Close"].astype(float), horizon, target_type).rename("target")).dropna()
    if len(dataset) <= context_window:
        raise ForecastError(
            f"Only {len(dataset)} usable rows are available for a {context_window}-day context window."
        )

    sequences = np.lib.stride_tricks.sliding_window_view(
        dataset[feature_columns].to_numpy(dtype=float),
        window_shape=context_window,
        axis=0,
    ).transpose(0, 2, 1)
    X = np.ascontiguousarray(sequences.reshape(len(sequences), -1))
    y = dataset["target"].to_numpy(dtype=float)[context_window - 1:]
    sample_dates = dataset.index[context_window - 1:]
    if len(X) != len(y) or len(X) != len(sample_dates):
        raise RuntimeError("Context windows and forecast targets are misaligned.")
    return features, feature_columns, X, y, sample_dates


TORCH_MODEL = "pytorch"
MODEL_TYPES = {"random_forest", "extra_trees", TORCH_MODEL}


def _check_model_type(model_type):
    if model_type not in MODEL_TYPES:
        raise ValueError("Model type must be 'random_forest', 'extra_trees' or 'pytorch'.")


def _model_class(model_type):
    _check_model_type(model_type)
    return {
        "random_forest": RandomForestRegressor,
        "extra_trees": ExtraTreesRegressor,
    }[model_type]


def _make_estimator(model_class, n_estimators, max_depth):
    return model_class(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=4,
        max_features=0.8,
        random_state=None,
        n_jobs=1,
    )


def _split_indices(indices, strategy, fraction, horizon, context_window, chronological_error):
    """Split sample indices into train/validation, independently for each call."""
    if strategy == "random":
        return train_test_split(indices, test_size=fraction, random_state=None, shuffle=True)
    split = int(len(indices) * (1 - fraction))
    train_end = split - horizon - context_window + 1
    if train_end < 40 or len(indices) - split < 20:
        raise ForecastError(chronological_error)
    return indices[:train_end], indices[split:]


def _fit_member(
    model_type, X, y, train_indices, validation_indices,
    context_window, n_estimators, max_depth, max_epochs, patience, network=None,
):
    """Fit one ensemble member; returns (model, validation MAE, early-stop epoch or None)."""
    if model_type == TORCH_MODEL:
        model = TorchSequenceRegressor(
            context_window, max_epochs=max_epochs, patience=patience, **(network or {})
        )
        model.fit(X[train_indices], y[train_indices], X[validation_indices], y[validation_indices])
        stop_epoch = model.best_epoch
    else:
        model = _make_estimator(_model_class(model_type), n_estimators, max_depth)
        model.fit(X[train_indices], y[train_indices])
        stop_epoch = None
    error = mean_absolute_error(y[validation_indices], model.predict(X[validation_indices]))
    return model, float(error), stop_epoch


def evaluate_backtest(
    history,
    horizon,
    test_months,
    model_type="random_forest",
    target_type="average",
    feature_profile="technical",
    n_estimators=100,
    max_depth=6,
    validation_fraction=0.2,
    context_window=32,
    ensemble_members=3,
    validation_strategy="random",
    max_epochs=60,
    patience=6,
    network=None,
    walk_forward=False,
    progress=None,
):
    """Hide the last ``test_months`` months, train on what came before, score the hidden months.

    By default one ensemble is trained once on examples whose targets end before the hidden
    period starts and then forecasts every hidden month. With ``walk_forward`` the hidden
    period is cut into one-month folds and a fresh ensemble is trained per fold (later folds
    then see earlier hidden months). Origins whose full horizon has not yet occurred are
    never scored. ``progress`` is called with a dict after each ensemble member is trained.
    """
    if test_months < 1 or test_months > 12:
        raise ValueError("The backtest period must be between 1 and 12 months.")
    if context_window < 5 or context_window > 120:
        raise ValueError("Context windows must be between 5 and 120 trading days.")
    if ensemble_members < 1 or ensemble_members > 20:
        raise ValueError("Ensemble size must be between 1 and 20 models.")
    if validation_strategy not in {"random", "chronological"}:
        raise ValueError("Validation strategy must be 'random' or 'chronological'.")
    _check_model_type(model_type)

    features, feature_columns, X, y, sample_dates = _build_sequences(
        history, horizon, target_type, feature_profile, context_window
    )
    if len(X) < 100:
        raise ForecastError("There is not enough history for the selected context and test window.")

    last_date = history.index[-1]
    sample_positions = history.index.get_indexer(sample_dates)
    scored = sample_positions + horizon < len(history)

    actual_parts, prediction_parts, test_index_parts = [], [], []
    fold_maes = []
    validation_errors = []
    stop_epochs = []
    training_sizes = []
    hidden_start = int(history.index.searchsorted(last_date - pd.DateOffset(months=test_months)))
    if walk_forward:
        fold_ranges = [
            (
                int(history.index.searchsorted(last_date - pd.DateOffset(months=test_months - fold))),
                len(history) if fold == test_months - 1
                else int(history.index.searchsorted(last_date - pd.DateOffset(months=test_months - fold - 1))),
            )
            for fold in range(test_months)
        ]
    else:
        fold_ranges = [(hidden_start, len(history))]
    for fold, (fold_start, fold_end) in enumerate(fold_ranges):
        test_indices = np.flatnonzero(
            (sample_positions >= fold_start) & (sample_positions < fold_end) & scored
        )
        if len(test_indices) < 5:
            continue
        training_candidates = np.flatnonzero(sample_positions + horizon < fold_start)
        if len(training_candidates) < 60:
            raise ForecastError("There is not enough pre-test history to train the selected models.")

        member_predictions = []
        for member in range(ensemble_members):
            train_indices, validation_indices = _split_indices(
                training_candidates, validation_strategy, validation_fraction, horizon,
                context_window, "There is not enough pre-test history for chronological validation.",
            )
            model, validation_error, stop_epoch = _fit_member(
                model_type, X, y, train_indices, validation_indices,
                context_window, n_estimators, max_depth, max_epochs, patience, network,
            )
            validation_errors.append(validation_error)
            if stop_epoch is not None:
                stop_epochs.append(stop_epoch)
            member_predictions.append(model.predict(X[test_indices]))
            if progress is not None:
                progress({
                    "type": "member",
                    "context_window": context_window,
                    "fold": fold + 1,
                    "member": member + 1,
                    "members": ensemble_members,
                    "training_samples": int(len(train_indices)),
                    "validation_samples": int(len(validation_indices)),
                    "best_epoch": stop_epoch,
                    "validation_mae": validation_error,
                    "val_loss": getattr(model, "val_loss_history", None),
                    "train_loss": getattr(model, "train_loss_history", None),
                })

        fold_prediction = np.mean(np.vstack(member_predictions), axis=0)
        fold_actual = y[test_indices]
        fold_maes.append(float(mean_absolute_error(fold_actual, fold_prediction)))
        training_sizes.append(len(training_candidates))
        actual_parts.append(fold_actual)
        prediction_parts.append(fold_prediction)
        test_index_parts.append(test_indices)

    if not actual_parts or sum(len(part) for part in actual_parts) < 10:
        raise ForecastError(
            "The selected test period has too few completed forecast windows. "
            "Try a longer test period or a shorter forecast horizon."
        )

    actual = np.concatenate(actual_parts)
    predictions = np.concatenate(prediction_parts)
    test_indices = np.concatenate(test_index_parts)
    origin_dates = sample_dates[test_indices]
    origin_closes = history["Close"].astype(float).reindex(origin_dates).to_numpy()
    test_mae = float(mean_absolute_error(actual, predictions))
    return {
        "context_window": context_window,
        "ensemble_members": ensemble_members,
        "training_samples": int(training_sizes[-1]),
        "hidden_months": test_months,
        "test_samples": int(len(actual)),
        "test_start": sample_dates[test_indices.min()].strftime("%Y-%m-%d"),
        "test_end": sample_dates[test_indices.max()].strftime("%Y-%m-%d"),
        "folds": len(fold_maes),
        "fold_maes": fold_maes,
        "test_mae": test_mae,
        "test_rmse": float(np.sqrt(np.mean(np.square(actual - predictions)))),
        "baseline_mae": float(mean_absolute_error(actual, np.zeros_like(actual))),
        "direction_accuracy": float(np.mean(np.sign(actual) == np.sign(predictions))),
        "validation_mae": float(np.mean(validation_errors)),
        "validation_mae_spread": float(np.std(validation_errors)),
        "stop_epoch": float(np.mean(stop_epochs)) if stop_epochs else None,
        "series": {
            "dates": [date.strftime("%Y-%m-%d") for date in origin_dates],
            "close": [round(float(value), 4) for value in origin_closes],
            "actual": [round(float(value), 5) for value in actual],
            "predicted": [round(float(value), 5) for value in predictions],
        },
        "test_target_mean": float(np.mean(actual)),
        "test_prediction_mean": float(np.mean(predictions)),
    }


def train_final_ensemble(
    history,
    horizon,
    model_type="random_forest",
    target_type="average",
    feature_profile="technical",
    n_estimators=100,
    max_depth=6,
    context_window=32,
    ensemble_members=3,
    validation_fraction=0.2,
    max_epochs=60,
    patience=6,
    network=None,
):
    """Fit final ensemble members on every eligible observation.

    PyTorch members first find their early-stopping epoch on a random validation
    split, then are retrained from scratch on all examples for that many epochs.
    """
    if context_window < 5 or context_window > 120:
        raise ValueError("Context windows must be between 5 and 120 trading days.")
    if ensemble_members < 1 or ensemble_members > 20:
        raise ValueError("Ensemble size must be between 1 and 20 models.")
    _check_model_type(model_type)

    features, feature_columns, X, y, _ = _build_sequences(
        history, horizon, target_type, feature_profile, context_window
    )
    if len(X) < 80:
        raise ForecastError("There is not enough history to train the final model.")
    latest_features = features[feature_columns].iloc[-context_window:]
    if len(latest_features) != context_window or latest_features.isna().any(axis=None):
        raise ForecastError("The latest Yahoo Finance data is incomplete for the selected context window.")
    latest_sequence = latest_features.to_numpy(dtype=float).reshape(1, -1)

    predictions = []
    stop_epochs = []
    all_indices = np.arange(len(X))
    for _ in range(ensemble_members):
        if model_type == TORCH_MODEL:
            train_indices, validation_indices = train_test_split(
                all_indices, test_size=validation_fraction, random_state=None, shuffle=True
            )
            _, _, stop_epoch = _fit_member(
                model_type, X, y, train_indices, validation_indices,
                context_window, n_estimators, max_depth, max_epochs, patience, network,
            )
            stop_epochs.append(stop_epoch)
            model = TorchSequenceRegressor(
                context_window, max_epochs=max_epochs, patience=patience, **(network or {})
            )
            model.fit(X, y, epochs=stop_epoch)
        else:
            model = _make_estimator(_model_class(model_type), n_estimators, max_depth)
            model.fit(X, y)
        predictions.append(float(model.predict(latest_sequence)[0]))

    predicted_change = float(np.mean(predictions))
    current_price = float(history["Close"].iloc[-1])
    return {
        "current_price": current_price,
        "predicted_change": predicted_change,
        "forecast_price": current_price * (1 + predicted_change),
        "prediction_spread": float(np.std(predictions)),
        "training_samples": int(len(X)),
        "data_as_of": history.index[-1].strftime("%Y-%m-%d"),
        "context_window": context_window,
        "ensemble_members": ensemble_members,
        "stop_epoch": float(np.mean(stop_epochs)) if stop_epochs else None,
    }


def fetch_history(ticker, period, refresh_data=False):
    cached = price_history_cache.load(ticker)
    latest = cached.index.max() if not cached.empty else None

    if cached.empty:
        fetch_kwargs = {"period": period}
    elif refresh_data:
        fetch_kwargs = {"start": (latest - pd.Timedelta(days=7)).strftime("%Y-%m-%d")}
    else:
        fetch_kwargs = None

    if fetch_kwargs is not None:
        try:
            downloaded = yf.Ticker(ticker).history(
                **fetch_kwargs,
                interval="1d",
                auto_adjust=True,
                actions=False,
            )
        except Exception as exc:
            raise ForecastError(f"Yahoo Finance could not fetch this ticker: {exc}") from exc
        if downloaded is not None and not downloaded.empty:
            price_history_cache.save(ticker, downloaded)
            requested_from = (
                (date.today() - timedelta(days=365 * HISTORY_YEARS[period])).isoformat()
                if "period" in fetch_kwargs else None
            )
            price_history_cache.record_fetch(ticker, requested_from)
            cached = price_history_cache.load(ticker)
        elif cached.empty:
            raise ForecastError("Yahoo Finance returned no price history for this ticker.")

    if not cached.empty:
        earliest_requested = pd.Timestamp(date.today() - timedelta(days=365 * HISTORY_YEARS[period]))
        already_requested = (price_history_cache.coverage([ticker]).get(ticker) or {}).get("requested_from")
        if cached.index.min() > earliest_requested and not (
            already_requested and pd.Timestamp(already_requested) <= earliest_requested + pd.Timedelta(days=3)
        ):
            try:
                earlier = yf.Ticker(ticker).history(
                    start=earliest_requested.strftime("%Y-%m-%d"),
                    end=cached.index.min().strftime("%Y-%m-%d"),
                    interval="1d",
                    auto_adjust=True,
                    actions=False,
                )
            except Exception as exc:
                raise ForecastError(f"Yahoo Finance could not fetch the requested history: {exc}") from exc
            price_history_cache.record_fetch(ticker, earliest_requested.strftime("%Y-%m-%d"))
            if earlier is not None and not earlier.empty:
                price_history_cache.save(ticker, earlier)
                cached = price_history_cache.load(ticker)

        cutoff = pd.Timestamp(date.today() - timedelta(days=365 * HISTORY_YEARS[period]))
        cached = cached.loc[cached.index >= cutoff]

    if cached.empty:
        raise ForecastError("Yahoo Finance returned no price history for this ticker.")
    return cached.sort_index()


def predict_ticker(
    ticker,
    period,
    horizon,
    model_type="random_forest",
    target_type="average",
    feature_profile="technical",
    n_estimators=100,
    max_depth=6,
    validation_fraction=0.2,
    context_windows=(32,),
    ensemble_members=3,
    validation_strategy="random",
    refresh_data=False,
    max_epochs=60,
    patience=6,
    network=None,
):
    history = fetch_history(ticker, period, refresh_data=refresh_data)
    forecasts = []
    for context_window in context_windows:
        (
            predicted_change,
            validation_mae,
            sample_count,
            prediction_spread,
            validation_mae_spread,
        ) = fit_and_predict(
            history,
            horizon,
            model_type=model_type,
            target_type=target_type,
            feature_profile=feature_profile,
            n_estimators=n_estimators,
            max_depth=max_depth,
            validation_fraction=validation_fraction,
            context_window=context_window,
            ensemble_members=ensemble_members,
            validation_strategy=validation_strategy,
            max_epochs=max_epochs,
            patience=patience,
            network=network,
        )
        current_price = float(history["Close"].iloc[-1])
        forecasts.append(Forecast(
            ticker=ticker,
            current_price=current_price,
            predicted_change=predicted_change,
            forecast_price=current_price * (1 + predicted_change),
            validation_mae=validation_mae,
            data_as_of=history.index[-1].strftime("%Y-%m-%d"),
            training_samples=sample_count,
            context_window=context_window,
            ensemble_members=ensemble_members,
            prediction_spread=prediction_spread,
            validation_mae_spread=validation_mae_spread,
            validation_strategy=validation_strategy,
        ).to_dict())
    return forecasts
