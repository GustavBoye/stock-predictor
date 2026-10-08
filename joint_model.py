"""Joint multi-stock ensemble, modelled on the original Keras notebook.

Every stock's close, volume, high and low become input channels of one network, so a
single model sees the whole market at once and predicts every stock's future change.
Each ensemble member draws its own random architecture (SpatialDropout1D, Dropout,
2-4 SeparableConv1D blocks with LayerNorm + GELU, then a small dense head), its own
random validation split, and stops training when validation loss stops improving.
"""

import copy
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from predictor import ForecastError
from trends import TrendsError, prepare_trends

FIELDS = {"close": "Close", "volume": "Volume", "high": "High", "low": "Low"}
PRICE_FIELDS = {"close", "high", "low"}

# Ranges from the original notebook's build_model().
DEFAULT_ARCHITECTURE = {
    "spatial_dropout": (0.4, 0.85),
    "dropout": (0.1, 0.7),
    "conv_blocks": (2, 4),
    "dense_units": (16, 64),
    "randomize": True,
    # Design options. The notebook used: width = same as the inputs, kernel 3, stride 2, input dropout on.
    "conv_width": 0,
    "kernel_size": 3,
    "stride": 2,
    "input_dropout_enabled": True,
}

DEFAULT_TRAINING = {
    "validation_fraction": 0.2,
    "max_epochs": 100,
    "patience": 16,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "augment_inverted": True,
}


def training_threads():
    """Threads for one training run: the physical core count. Using every logical (hyper-threaded)
    core makes these small networks several times slower, especially when other programs are busy."""
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except Exception:
        physical = None
    return max(1, min(physical or (os.cpu_count() or 2) // 2, 8))


class Cancelled(ForecastError):
    """Raised from a progress callback to stop training."""


class MemberSkipped(Exception):
    """Raised while training one ensemble member to discard it (``by`` is "user" or "auto")."""

    def __init__(self, by, reason):
        super().__init__(reason)
        self.by = by
        self.reason = reason


# ---------------------------------------------------------------- data

def assemble_panel(histories, fields, min_coverage=0.9):
    """Align every ticker on one date index.

    Returns (panel, kept_tickers, excluded) where panel maps field name to a
    dates x tickers DataFrame. Stocks with too little history over the period are
    excluded (with a reason) because the joint model needs all stocks on the same dates.
    """
    closes = pd.DataFrame({ticker: history["Close"] for ticker, history in histories.items()}).sort_index()
    if closes.empty:
        raise ForecastError("No price history is available for the selected stocks.")
    coverage = closes.notna().sum() / len(closes)
    kept = [ticker for ticker in closes.columns if coverage[ticker] >= min_coverage]
    excluded = {
        ticker: (
            f"Only {coverage[ticker]:.0%} of the period has prices (history starts "
            f"{histories[ticker].index.min():%Y-%m-%d}). The joint model needs every stock on the same dates, "
            "so it was left out. Choose a shorter history period to include it."
        )
        for ticker in closes.columns if ticker not in kept
    }
    if len(kept) < 2:
        raise ForecastError("At least two stocks with history across the whole period are needed for the joint model.")

    start = max(histories[ticker].index.min() for ticker in kept)
    panel = {}
    for field in ["close", *[name for name in fields if name != "close"]]:
        column = FIELDS[field]
        frame = pd.DataFrame({ticker: histories[ticker][column] for ticker in kept}).sort_index()
        panel[field] = frame.loc[frame.index >= start].astype(float).ffill()
    complete = np.logical_and.reduce([frame.notna().all(axis=1).to_numpy() for frame in panel.values()])
    for field in panel:
        panel[field] = panel[field].loc[complete]
    if len(panel["close"]) < 120:
        raise ForecastError("Fewer than 120 shared trading days remain after aligning the stocks. Use a longer history.")
    return panel, kept, excluded


def _window_minmax(windows):
    """Min-max scale each window per channel, like normalize_min_max() in the notebook."""
    low = windows.min(axis=1, keepdims=True)
    span = windows.max(axis=1, keepdims=True) - low
    scaled = np.where(span > 0, (windows - low) / np.where(span > 0, span, 1.0), 0.5)
    return scaled.astype(np.float32)


def build_windows(panel, fields, context_window, horizon, target_type, extra=None):
    """Build inputs (samples, days, channels), targets (samples, stocks) and origin positions.

    Channels are ordered field by field: all closes, then all volumes, highs, lows.
    The target is the relative change from the window's last close to the average (or
    final) close over the next ``horizon`` days; it is NaN where the future is unknown.
    """
    ordered = ["close", *[name for name in fields if name != "close"]]
    values = np.concatenate([panel[name].to_numpy(dtype=np.float32) for name in ordered], axis=1)
    n_trend = 0
    if extra is not None:
        if not extra.index.equals(panel["close"].index):
            raise ForecastError("The Google Trends inputs are not aligned with the trading days.")
        values = np.concatenate([values, extra.to_numpy(dtype=np.float32)], axis=1)
        n_trend = extra.shape[1]
    windows = np.lib.stride_tricks.sliding_window_view(values, context_window, axis=0).transpose(0, 2, 1)
    X = _window_minmax(windows)
    origins = np.arange(context_window - 1, len(values))

    close = panel["close"].to_numpy(dtype=np.float64)
    future = np.full((len(close), close.shape[1]), np.nan)
    for position in range(len(close) - horizon):
        upcoming = close[position + 1:position + horizon + 1]
        future[position] = upcoming.mean(axis=0) if target_type == "average" else upcoming[-1]
    targets = future / close - 1
    channel_fields = [name for name in ordered for _ in range(close.shape[1])] + ["trend"] * n_trend
    return X, targets[origins].astype(np.float32), origins, channel_fields


def mirror_windows(X, channel_fields):
    """The notebook's 'inverted' augmentation: flip prices upside down (high and low swap roles)."""
    mirrored = X.copy()
    fields = np.array(channel_fields)
    for name in PRICE_FIELDS:
        mirrored[:, :, fields == name] = 1.0 - X[:, :, fields == name]
    if "high" in channel_fields and "low" in channel_fields:
        high, low = fields == "high", fields == "low"
        mirrored[:, :, high], mirrored[:, :, low] = mirrored[:, :, low].copy(), mirrored[:, :, high].copy()
    return mirrored


# ---------------------------------------------------------------- network

def draw_architecture(ranges, rng):
    """Draw one member's architecture from the configured ranges (midpoints when not randomized)."""
    def pick(key):
        low, high = ranges[key]
        return rng.uniform(low, high) if ranges["randomize"] else (low + high) / 2

    def pick_int(low, high):
        return rng.randint(low, high) if ranges["randomize"] else (low + high) // 2

    units_low, units_high = ranges["dense_units"]
    blocks_low, blocks_high = ranges["conv_blocks"]
    extra = ranges["randomize"] and rng.random() < 0.5
    return {
        "spatial_dropout": round(pick("spatial_dropout"), 2),
        "input_dropout": round(pick("dropout"), 2),
        "conv_blocks": pick_int(blocks_low, blocks_high),
        "head_dropout": round(pick("dropout"), 2),
        "dense1": pick_int(units_low, units_high),
        "mid_dropout": round(pick("dropout"), 2),
        "dense2": pick_int(max(4, units_low // 2), units_high),
        "extra_dense": pick_int(max(4, units_low // 2), units_high) if extra else 0,
        "extra_norm": bool(extra and rng.random() < 0.5),
        "conv_width": ranges.get("conv_width", 0),
        "kernel_size": ranges.get("kernel_size", 3),
        "stride": ranges.get("stride", 2),
        "input_dropout_enabled": ranges.get("input_dropout_enabled", True),
    }


def describe_architecture(arch, channels, outputs):
    width = arch.get("conv_width", 0)
    block = "SeparableConv1D" + (f"→{width}" if width else "")
    parts = [f"SpatialDropout {arch['spatial_dropout']:.2f}"]
    if arch.get("input_dropout_enabled", True):
        parts.append(f"Dropout {arch['input_dropout']:.2f}")
    parts.append(f"{arch['conv_blocks']}× [{block} → LayerNorm → GELU]")
    parts.append(f"Dropout {arch['head_dropout']:.2f}")
    parts.append(f"Dense {arch['dense1']} → Dense {arch['dense2']}" + (f" → Dense {arch['extra_dense']}" if arch["extra_dense"] else ""))
    parts.append(f"{outputs} outputs ({channels} input channels)")
    return " → ".join(parts)


class _ChannelNorm(nn.Module):
    """LayerNorm over channels for (batch, channels, time) tensors, as Keras does on the last axis."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _SeparableConv1d(nn.Module):
    """Depthwise conv (one filter per channel) followed by a 1x1 pointwise conv that mixes channels."""

    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, kernel_size=kernel_size, stride=stride,
            padding=kernel_size // 2, groups=in_channels,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class JointNet(nn.Module):
    def __init__(self, channels, steps, outputs, arch):
        super().__init__()
        kernel = arch.get("kernel_size", 3)
        stride = arch.get("stride", 2)
        width = arch.get("conv_width", 0) or channels
        # Dropout1d zeroes whole channels, i.e. Keras SpatialDropout1D.
        self.spatial_dropout = nn.Dropout1d(arch["spatial_dropout"])
        self.input_dropout = nn.Dropout(arch["input_dropout"]) if arch.get("input_dropout_enabled", True) else nn.Identity()
        blocks = []
        length = steps
        current = channels
        for _ in range(arch["conv_blocks"]):
            blocks += [_SeparableConv1d(current, width, kernel, stride), _ChannelNorm(width), nn.GELU()]
            current = width
            length = math.ceil(length / stride)
        self.blocks = nn.Sequential(*blocks)
        head = [
            nn.Flatten(),
            nn.Dropout(arch["head_dropout"]),
            nn.Linear(current * length, arch["dense1"]), nn.GELU(),
            nn.LayerNorm(arch["dense1"]),
            nn.Dropout(arch["mid_dropout"]),
            nn.Linear(arch["dense1"], arch["dense2"]), nn.GELU(),
        ]
        dense_width = arch["dense2"]
        if arch["extra_dense"]:
            if arch["extra_norm"]:
                head.append(nn.LayerNorm(dense_width))
            head += [nn.Linear(dense_width, arch["extra_dense"]), nn.GELU()]
            dense_width = arch["extra_dense"]
        head.append(nn.Linear(dense_width, outputs))
        self.head = nn.Sequential(*head)

    def forward(self, x):
        # x: (batch, channels, days)
        return self.head(self.blocks(self.input_dropout(self.spatial_dropout(x))))


# ---------------------------------------------------------------- shape / speed summary

def _extreme_architecture(ranges, largest):
    pick = (lambda pair: pair[1]) if largest else (lambda pair: pair[0])
    units = pick(ranges["dense_units"])
    return {
        "spatial_dropout": pick(ranges["spatial_dropout"]), "input_dropout": pick(ranges["dropout"]),
        "conv_blocks": pick(ranges["conv_blocks"]), "head_dropout": pick(ranges["dropout"]),
        "dense1": units, "mid_dropout": pick(ranges["dropout"]),
        "dense2": pick((max(4, ranges["dense_units"][0] // 2), ranges["dense_units"][1])),
        "extra_dense": pick((max(4, ranges["dense_units"][0] // 2), ranges["dense_units"][1])) if largest else 0,
        "extra_norm": False,
        "conv_width": ranges.get("conv_width", 0), "kernel_size": ranges.get("kernel_size", 3),
        "stride": ranges.get("stride", 2), "input_dropout_enabled": ranges.get("input_dropout_enabled", True),
    }


def _layer_rows(net, channels, steps):
    """Run one example through the net and record each layer's output shape, parameters and multiply-adds."""
    rows, hooks = [], []

    def label(name, module):
        if isinstance(module, nn.Dropout1d):
            return "Spatial dropout", "drops whole channels while training"
        if isinstance(module, nn.Dropout):
            return "Dropout", f"p = {module.p:.2f}"
        if isinstance(module, nn.Conv1d):
            kind = "depthwise" if module.groups > 1 else "pointwise"
            block = int(name.split(".")[1]) // 3 + 1
            detail = (f"one {module.kernel_size[0]}-wide filter per channel, stride {module.stride[0]}"
                      if kind == "depthwise" else "mixes channels (1×1) — the heavy part")
            return f"Block {block} · {kind} conv", detail
        if isinstance(module, _ChannelNorm):
            return "LayerNorm", "normalises across channels"
        if isinstance(module, nn.GELU):
            return "GELU", "activation"
        if isinstance(module, nn.Flatten):
            return "Flatten", "all channels × days → one vector"
        if isinstance(module, nn.Linear):
            return "Dense", f"{module.in_features} → {module.out_features}"
        if isinstance(module, nn.LayerNorm):
            return "LayerNorm", f"{module.normalized_shape[0]} units"
        return type(module).__name__, ""

    def hook(name, module):
        def record(_, inputs, output):
            params = sum(p.numel() for p in module.parameters())
            macs = 0
            if isinstance(module, nn.Conv1d):
                macs = int(output.shape[1] * output.shape[2] * (module.in_channels // module.groups) * module.kernel_size[0])
            elif isinstance(module, nn.Linear):
                macs = module.in_features * module.out_features
            title, detail = label(name, module)
            shape = list(output.shape[1:])
            if isinstance(module, nn.LayerNorm) and name.startswith("blocks"):
                shape.reverse()  # the block norm sees (days, channels); show channels × days like its neighbours
            rows.append({
                "layer": title, "detail": detail, "shape": shape,
                "params": params, "macs": macs,
            })
        return record

    skip = (nn.Sequential, _SeparableConv1d, JointNet)
    for name, module in net.named_modules():
        if name and not isinstance(module, skip + (nn.Identity,)) and not list(module.children()):
            hooks.append(module.register_forward_hook(hook(name, module)))
    net.eval()
    with torch.no_grad():
        net(torch.zeros(1, channels, steps))
    for handle in hooks:
        handle.remove()
    return rows


def _count(net):
    return sum(p.numel() for p in net.parameters())


def _macs(net, channels, steps):
    return sum(row["macs"] for row in _layer_rows(net, channels, steps))


def benchmark_step_seconds(nets, channels, steps, outputs, batch_size, rounds=6, inner=4):
    """Median seconds per training step for each net, timed in alternation so that background load
    and warm-up affect all of them equally. Uses the same thread setting as training."""
    torch.set_num_threads(training_threads())
    x = torch.randn(batch_size, channels, steps)
    y = torch.randn(batch_size, outputs)
    optimizers = [torch.optim.AdamW(net.parameters(), lr=1e-3) for net in nets]
    times = [[] for _ in nets]
    for round_index in range(rounds):
        for index, (net, optimizer) in enumerate(zip(nets, optimizers)):
            net.train()
            for step in range(inner):
                started = time.perf_counter()
                optimizer.zero_grad()
                nn.functional.mse_loss(net(x), y).backward()
                optimizer.step()
                if round_index and step:  # skip warm-up
                    times[index].append(time.perf_counter() - started)
    return [float(np.median(values)) for values in times]


def summarize_network(channels, steps, outputs, ranges, show="middle", benchmark=None):
    """Exact layer table for one architecture, plus parameter/compute range across the configured ranges.

    ``show`` is "middle" (deterministic) or "random" (one draw, as a member would get).
    ``benchmark``, if given, is {"batch_size": int} and adds measured seconds per training step.
    """
    drawn = draw_architecture({**ranges, "randomize": show == "random" and ranges["randomize"]}, random.Random())
    net = JointNet(channels, steps, outputs, drawn)
    rows = _layer_rows(net, channels, steps)
    total_macs = sum(row["macs"] for row in rows) or 1
    for row in rows:
        row["macs_share"] = row["macs"] / total_macs

    small = JointNet(channels, steps, outputs, _extreme_architecture(ranges, False))
    large = JointNet(channels, steps, outputs, _extreme_architecture(ranges, True))
    notebook = JointNet(channels, steps, outputs, {**drawn, "conv_width": 0, "kernel_size": 3, "stride": 2, "input_dropout_enabled": True})
    summary = {
        "architecture": drawn,
        "description": describe_architecture(drawn, channels, outputs),
        "layers": rows,
        "params": _count(net),
        "macs": total_macs,
        "params_range": [_count(small), _count(large)],
        "macs_range": [_macs(small, channels, steps), _macs(large, channels, steps)],
        "notebook_params": _count(notebook),
        "notebook_macs": _macs(notebook, channels, steps),
        "input_shape": [channels, steps],
    }
    if benchmark:
        batch = benchmark["batch_size"]
        summary["step_seconds"], summary["notebook_step_seconds"] = benchmark_step_seconds(
            [net, notebook], channels, steps, outputs, batch
        )
    return summary


# ---------------------------------------------------------------- training

class _Member:
    """One trained ensemble member with its own target scaling."""

    def __init__(self, net, y_mean, y_std):
        self.net = net
        self.y_mean = y_mean
        self.y_std = y_std

    def predict(self, X, batch_size=256):
        self.net.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                batch = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size].transpose(0, 2, 1)))
                outputs.append(self.net(batch).numpy())
        return np.concatenate(outputs) * self.y_std + self.y_mean


def _train_network(X_train, y_train, X_val, y_val, arch, training, epochs=None, on_epoch=None):
    """Train one network. With validation data: early stopping + best-weight restore.

    Without validation data it trains exactly ``epochs`` epochs (used for the final refit).
    Returns (member, train_losses, val_losses, best_epoch).
    """
    torch.set_num_threads(training_threads())
    y_mean = np.nanmean(y_train, axis=0)
    y_std = np.nanstd(y_train, axis=0)
    y_std[~np.isfinite(y_std) | (y_std == 0)] = 1.0
    scale = lambda y: torch.from_numpy(((y - y_mean) / y_std).astype(np.float32))

    train_x = torch.from_numpy(np.ascontiguousarray(X_train.transpose(0, 2, 1)))
    train_y = scale(y_train)
    has_val = X_val is not None and len(X_val)
    if has_val:
        val_x = torch.from_numpy(np.ascontiguousarray(X_val.transpose(0, 2, 1)))
        val_y = scale(y_val)

    net = JointNet(train_x.shape[1], train_x.shape[2], train_y.shape[1], arch)
    optimizer = torch.optim.AdamW(net.parameters(), lr=training["learning_rate"])
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=max(2, training["patience"] // 3)
    )
    loss_function = nn.MSELoss()
    total_epochs = training["max_epochs"] if has_val else epochs
    best_loss, best_state, best_epoch, waited = np.inf, None, 0, 0
    train_losses, val_losses = [], []

    for epoch in range(1, total_epochs + 1):
        net.train()
        order = torch.randperm(len(train_x))
        batch_losses = []
        for start in range(0, len(order), training["batch_size"]):
            batch = order[start:start + training["batch_size"]]
            optimizer.zero_grad()
            loss = loss_function(net(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        train_losses.append(float(np.mean(batch_losses)))

        val_loss = None
        if has_val:
            net.eval()
            with torch.no_grad():
                val_loss = float(loss_function(net(val_x), val_y))
            val_losses.append(val_loss)
            plateau.step(val_loss)
            if val_loss < best_loss - 1e-4:
                best_loss, best_state, best_epoch, waited = val_loss, copy.deepcopy(net.state_dict()), epoch, 0
            else:
                waited += 1
        else:
            best_epoch = epoch

        signal = None
        if on_epoch:
            signal = on_epoch({
                "epoch": epoch,
                "train_loss": train_losses[-1],
                "val_loss": val_loss,
                "best_epoch": best_epoch,
                "best_val_loss": None if best_state is None else best_loss,
                "waited": waited,
                "patience": training["patience"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
        if signal == "stop":  # the user ended this member early: keep the best weights so far
            break
        if has_val and waited >= training["patience"]:
            break

    if best_state is not None:
        net.load_state_dict(best_state)
    return _Member(net, y_mean, y_std), train_losses, val_losses, best_epoch


def _member_split(candidates, fraction, rng):
    """Independent random validation split for one member (the 20%-per-member idea)."""
    shuffled = np.array(candidates)
    rng_np = np.random.default_rng(rng.randrange(2**32))
    rng_np.shuffle(shuffled)
    cut = max(1, int(round(len(shuffled) * fraction)))
    return np.sort(shuffled[cut:]), np.sort(shuffled[:cut])


def _with_mirror(X, y, channel_fields, enabled):
    if not enabled:
        return X, y
    return np.concatenate([X, mirror_windows(X, channel_fields)]), np.concatenate([y, -y])


def _run_members(X, y, candidates, channel_fields, settings, context_window, phase, emit, refit=False, on_member=None):
    """Train every ensemble member on ``candidates``.

    Returns (members, info, skipped). A member can be discarded by the user, or automatically when its
    best validation loss is still above ``skip_threshold`` after ``skip_after_epochs`` epochs; it can
    also be ended early with its best weights kept ("stop"). ``on_member(members, info)`` is called
    after each member that completes, so callers can report preliminary results.
    """
    training = settings["training"]
    control = settings.get("control")
    threshold = training.get("skip_threshold", 0) or 0
    grace = training.get("skip_after_epochs", 10)
    rng = random.Random()
    members, info, skipped = [], [], []
    count = settings["ensemble_members"]
    for index in range(count):
        number = index + 1
        arch = draw_architecture(settings["architecture"], rng)
        description = describe_architecture(arch, X.shape[2], y.shape[1])
        train_idx, val_idx = _member_split(candidates, training["validation_fraction"], rng)
        X_train, y_train = _with_mirror(X[train_idx], y[train_idx], channel_fields, training["augment_inverted"])

        def poll(update=None, number=number):
            action = control.pending_action(phase, context_window, number) if control else None
            if action == "discard":
                raise MemberSkipped("user", "Discarded by you")
            if (update and threshold and update.get("val_loss") is not None and update["epoch"] >= grace
                    and update.get("best_val_loss") is not None and update["best_val_loss"] > threshold):
                raise MemberSkipped(
                    "auto",
                    f"best validation loss {update['best_val_loss']:.3f} is still above your {threshold:.2f} limit "
                    f"after {update['epoch']} epochs",
                )
            return "stop" if action == "stop" else None

        def on_epoch(update, number=number, step="validate"):
            action = poll(update if step == "validate" else None, number)
            emit({"type": "epoch", "phase": phase, "step": step, "context_window": context_window,
                  "member": number, "members": count, **update})
            return action

        emit({"type": "member_start", "phase": phase, "context_window": context_window, "member": number,
              "members": count, "architecture": description, "training_samples": int(len(X_train)),
              "validation_samples": int(len(val_idx))})
        try:
            if control and control.pending_action(phase, context_window, number) == "discard":
                raise MemberSkipped("user", "Skipped before it started")
            member, train_losses, val_losses, best_epoch = _train_network(
                X_train, y_train, X[val_idx], y[val_idx], arch, training, on_epoch=on_epoch,
            )
            best_loss = val_losses[best_epoch - 1] if val_losses else None
            if threshold and best_loss is not None and best_loss > threshold:
                raise MemberSkipped(
                    "auto", f"best validation loss {best_loss:.3f} ended above your {threshold:.2f} limit",
                )
            validation_error = np.abs(member.predict(X[val_idx]) - y[val_idx])
            if refit:
                # Final phase: retrain from scratch on ALL examples for the epoch count early stopping found.
                X_all, y_all = _with_mirror(X[candidates], y[candidates], channel_fields, training["augment_inverted"])
                member, _, _, _ = _train_network(
                    X_all, y_all, None, None, arch, training, epochs=max(best_epoch, 1),
                    on_epoch=lambda update, number=number: on_epoch(update, number, "refit"),
                )
        except MemberSkipped as dropped:
            skipped.append({"member": number, "by": dropped.by, "reason": dropped.reason})
            emit({"type": "member_skipped", "phase": phase, "context_window": context_window, "member": number,
                  "members": count, "by": dropped.by, "reason": dropped.reason})
            continue
        members.append(member)
        record = {
            "member": number,
            "architecture": description,
            "best_epoch": best_epoch,
            "train_loss": train_losses,
            "val_loss": val_losses,
            "validation_mae": float(np.nanmean(validation_error)),
            "validation_mae_by_stock": np.nanmean(validation_error, axis=0),
        }
        info.append(record)
        emit({"type": "member", "phase": phase, "context_window": context_window, "members": count,
              **{key: value for key, value in record.items() if key != "validation_mae_by_stock"}})
        if on_member:
            on_member(members, info)
    if not members:
        raise ForecastError(
            "Every ensemble member was skipped, so there is nothing to forecast with. "
            "Loosen the auto-skip limit or train for longer."
        )
    return members, info, skipped


def _prepare(histories, settings, context_window):
    """Align the stocks, optionally add Google Trends channels, and build the training windows.

    When trends are configured the stock history is always trimmed to where every search term has a
    value, even in the comparison run that does not use them (``use`` False), so both runs see the same days.
    """
    panel, kept, excluded = assemble_panel(histories, settings["fields"])
    extra, trend_info = None, None
    trends = settings.get("trends")
    if trends:
        try:
            aligned, dropped = prepare_trends(trends["weekly"], panel["close"].index, trends["terms"])
        except TrendsError as exc:
            raise ForecastError(str(exc)) from exc
        start = aligned.index[0]
        panel = {name: frame.loc[frame.index >= start] for name, frame in panel.items()}
        if len(panel["close"]) < 120:
            raise ForecastError("Fewer than 120 trading days remain where Google Trends has data. Use fewer or different search terms.")
        trend_info = {"terms": list(aligned.columns), "dropped": dropped, "start": start.strftime("%Y-%m-%d")}
        if trends.get("use", True):
            extra = aligned.loc[panel["close"].index]
    X, y, origins, channel_fields = build_windows(
        panel, settings["fields"], context_window, settings["horizon"], settings["target_type"], extra
    )
    return panel, kept, excluded, X, y, origins, channel_fields, extra, trend_info


def dependence_matrix(members, X, n_stocks, n_extra=0, seed=0):
    """How much each stock's prediction relies on each stock's prices, as shares that sum to 1 per target.

    Permutation test: for stock j, its price/volume channels are shuffled across examples (so they no
    longer match the other stocks' windows) and we measure how far every stock's ensemble prediction
    moves. ``share[i][j]`` is the part of target i's total movement caused by shuffling stock j.
    The last ``n_extra`` channels (Google Trends terms) are extra sources: the result has one column per
    stock followed by one per search term. This describes what the trained model uses, not a causal link.
    """
    rng = np.random.default_rng(seed)
    base = np.mean([member.predict(X) for member in members], axis=0)
    stock_channels = X.shape[2] - n_extra
    fields = stock_channels // n_stocks
    permutation = rng.permutation(len(X))
    shuffled_source = X[permutation]
    sources = n_stocks + n_extra
    movement = np.zeros((n_stocks, sources))
    for source in range(sources):
        if source < n_stocks:
            columns = [field * n_stocks + source for field in range(fields)]
        else:
            columns = [stock_channels + source - n_stocks]
        changed = X.copy()
        changed[:, :, columns] = shuffled_source[:, :, columns]
        shifted = np.mean([member.predict(changed) for member in members], axis=0)
        movement[:, source] = np.mean(np.abs(shifted - base), axis=0)
    totals = movement.sum(axis=1, keepdims=True)
    return np.where(totals > 0, movement / np.where(totals > 0, totals, 1.0), 1.0 / sources)


def term_usefulness(members, X, y, n_stocks, n_extra, repeats=3, seed=1):
    """Does the hidden-months error get worse when the Google Trends inputs are shuffled?

    For one term (and for all terms together) its channels are shuffled across the examples, which breaks
    their link to the stock windows, and each stock's mean absolute error is compared with the original.
    ``relative`` is the average change in error as a fraction of the original error (positive means the
    inputs were helping), ``hurt`` how many stocks got worse. Averaged over a few different shuffles.
    """
    rng = np.random.default_rng(seed)
    stock_channels = X.shape[2] - n_extra

    def error(inputs):
        predictions = np.mean([member.predict(inputs) for member in members], axis=0)
        return np.mean(np.abs(y - predictions), axis=0)

    base = error(X)
    scale = np.where(base > 0, base, 1.0)

    def shuffled_effect(columns):
        changes = []
        for _ in range(repeats):
            permutation = rng.permutation(len(X))
            changed = X.copy()
            changed[:, :, columns] = X[permutation][:, :, columns]
            changes.append(error(changed) - base)
        delta = np.mean(changes, axis=0)
        return {"relative": float(np.mean(delta / scale)), "hurt": int(np.sum(delta > 0))}

    return {
        "per_term": [shuffled_effect([stock_channels + term]) for term in range(n_extra)],
        "all": shuffled_effect(list(range(stock_channels, stock_channels + n_extra))),
        "samples": int(len(X)),
        "repeats": repeats,
        "stocks": int(n_stocks),
    }


def return_correlation(close_prices):
    """Pearson correlation of daily returns between every pair of stocks."""
    returns = close_prices.pct_change().dropna(how="all").fillna(0.0).to_numpy()
    if len(returns) < 3:
        return np.eye(close_prices.shape[1])
    matrix = np.corrcoef(returns.T)
    return np.nan_to_num(matrix, nan=0.0)


def trend_correlation(close_prices, extra, days=5):
    """Correlation between how unusual a term's searching is and each stock's next-5-day return."""
    forward = (close_prices.shift(-days) / close_prices - 1).to_numpy()
    terms = extra.to_numpy()
    matrix = np.zeros((forward.shape[1], terms.shape[1]))
    for stock in range(forward.shape[1]):
        for term in range(terms.shape[1]):
            ok = np.isfinite(forward[:, stock]) & np.isfinite(terms[:, term])
            if ok.sum() > 10 and forward[ok, stock].std() > 0 and terms[ok, term].std() > 0:
                matrix[stock, term] = np.corrcoef(forward[ok, stock], terms[ok, term])[0, 1]
    return matrix


def evaluate_joint(histories, settings, context_window, test_months, emit=lambda event: None,
                   phase="evaluate", full=True):
    """Hide the last ``test_months`` months, train the joint ensemble on what came before,
    and score every stock's forecasts over the hidden months.

    After each member finishes, a ``partial`` event carries the grade of the ensemble so far.
    ``phase`` labels the run in progress events ("baseline" for the no-trends comparison run), and with
    ``full`` False the extra analyses (member subsets, dependence) are skipped.
    """
    panel, kept, excluded, X, y, origins, channel_fields, extra, trend_info = _prepare(histories, settings, context_window)
    dates = panel["close"].index
    horizon = settings["horizon"]
    hidden_start = int(dates.searchsorted(dates[-1] - pd.DateOffset(months=test_months)))
    has_target = ~np.isnan(y).any(axis=1)
    train_candidates = np.flatnonzero((origins + horizon < hidden_start) & has_target)
    test_indices = np.flatnonzero((origins >= hidden_start) & has_target)
    if len(test_indices) < 5:
        raise ForecastError(
            "The hidden period has too few completed forecast windows. Hide more months or use a shorter forecast window."
        )
    if len(train_candidates) < 60:
        raise ForecastError("There is not enough history before the hidden months. Use a longer history period.")

    actual = y[test_indices]
    origin_dates = dates[origins[test_indices]]
    closes = panel["close"].to_numpy()[origins[test_indices]]
    member_predictions = []

    def build_results(info):
        predictions = np.mean(np.stack(member_predictions), axis=0)
        stop_epochs = [record["best_epoch"] for record in info]
        validation_by_stock = np.stack([record["validation_mae_by_stock"] for record in info])
        results = []
        for column, ticker in enumerate(kept):
            truth, guess = actual[:, column], predictions[:, column]
            results.append({
                "ticker": ticker,
                "context_window": context_window,
                "ensemble_members": len(member_predictions),
                "training_samples": int(len(train_candidates)),
                "hidden_months": test_months,
                "test_samples": int(len(truth)),
                "test_start": origin_dates[0].strftime("%Y-%m-%d"),
                "test_end": origin_dates[-1].strftime("%Y-%m-%d"),
                "test_mae": float(np.mean(np.abs(truth - guess))),
                "test_rmse": float(np.sqrt(np.mean(np.square(truth - guess)))),
                "baseline_mae": float(np.mean(np.abs(truth))),
                "direction_accuracy": float(np.mean(np.sign(truth) == np.sign(guess))),
                "validation_mae": float(validation_by_stock[:, column].mean()),
                "validation_mae_spread": float(validation_by_stock[:, column].std()),
                "stop_epoch": float(np.mean(stop_epochs)),
                "series": {
                    "dates": [day.strftime("%Y-%m-%d") for day in origin_dates],
                    "close": [round(float(value), 4) for value in closes[:, column]],
                    "actual": [round(float(value), 5) for value in truth],
                    "predicted": [round(float(value), 5) for value in guess],
                },
            })
        return results

    def subset_grades(info):
        """Grade the ensemble made of only the best-k members, ranked by their own validation loss.

        Ranking uses validation loss, which is known before the hidden months are seen, so this is a
        fair 'what if we had kept only the best members' and not hindsight selection on the test.
        """
        n = len(member_predictions)
        if n < 2:
            return []
        losses = [record["val_loss"][record["best_epoch"] - 1] for record in info]
        order = [int(index) for index in np.argsort(losses)]
        sizes = list(range(1, n + 1)) if n <= 6 else sorted({1, 2, 3, n // 2, (3 * n) // 4, n})
        stacked = np.stack(member_predictions)
        baseline = np.mean(np.abs(actual), axis=0)
        rows = []
        for k in sizes:
            chosen = order[:k]
            predictions = stacked[chosen].mean(axis=0)
            miss = np.mean(np.abs(actual - predictions), axis=0)
            skill = np.where(baseline > 0, 1 - miss / np.where(baseline > 0, baseline, 1.0), 0.0)
            rows.append({
                "kept": k,
                "members": [info[index]["member"] for index in chosen],
                "median_skill": float(np.median(skill)),
                "beat": int(np.sum(skill > 0)),
                "stocks": int(len(skill)),
                "direction": float(np.mean(np.sign(actual) == np.sign(predictions))),
                "worst_kept_val_loss": float(losses[chosen[-1]]),
            })
        return rows

    def on_member(members, info):
        member_predictions.append(members[-1].predict(X[test_indices]))
        if full:
            emit({"type": "partial", "phase": phase, "context_window": context_window,
                  "members_done": len(members), "members": settings["ensemble_members"],
                  "results": build_results(info), "subsets": subset_grades(info)})

    members, info, skipped = _run_members(
        X, y, train_candidates, channel_fields, settings, context_window, phase, emit, on_member=on_member,
    )
    if not full:
        return build_results(info), excluded, _public_info(info), skipped, {"subsets": [], "dependence": None, "trends": trend_info}
    emit({"type": "dependence_start", "context_window": context_window})
    # A spread-out sample of the hidden-month windows keeps the 116 permutation passes quick.
    sample = test_indices[np.linspace(0, len(test_indices) - 1, min(len(test_indices), 48)).astype(int)]
    n_extra = 0 if extra is None else extra.shape[1]
    effect = None
    if n_extra:
        usefulness_sample = test_indices[np.linspace(0, len(test_indices) - 1, min(len(test_indices), 96)).astype(int)]
        effect = term_usefulness(members, X[usefulness_sample], y[usefulness_sample], len(kept), n_extra)
    share = dependence_matrix(members, X[sample], len(kept), n_extra)
    correlation = return_correlation(panel["close"])
    extras = {
        "subsets": subset_grades(info),
        "trends": trend_info,
        "dependence": {
            "tickers": list(kept),
            "terms": [] if extra is None else list(extra.columns),
            "samples": int(len(sample)),
            "share": np.round(share, 4).tolist(),
            "correlation": np.round(correlation, 3).tolist(),
            "trend_correlation": [] if extra is None else np.round(trend_correlation(panel["close"], extra), 3).tolist(),
            "term_effect": effect,
        },
    }
    return build_results(info), excluded, _public_info(info), skipped, extras


def train_final_joint(histories, settings, context_window, emit=lambda event: None):
    """Train the final joint ensemble on all examples and forecast from the latest window.

    After each member finishes, a ``partial`` event carries the forecasts of the ensemble so far.
    """
    panel, kept, excluded, X, y, origins, channel_fields, extra, trend_info = _prepare(histories, settings, context_window)
    candidates = np.flatnonzero(~np.isnan(y).any(axis=1))
    if len(candidates) < 60:
        raise ForecastError("There is not enough history to train the final model.")
    last_close = panel["close"].iloc[-1]
    data_as_of = panel["close"].index[-1].strftime("%Y-%m-%d")
    member_forecasts = []

    def build_results(info):
        forecasts = np.stack(member_forecasts)
        results = []
        for column, ticker in enumerate(kept):
            change = float(forecasts[:, column].mean())
            price = float(last_close[ticker])
            results.append({
                "ticker": ticker,
                "context_window": context_window,
                "current_price": price,
                "predicted_change": change,
                "forecast_price": price * (1 + change),
                "prediction_spread": float(forecasts[:, column].std()),
                "training_samples": int(len(candidates)),
                "data_as_of": data_as_of,
                "ensemble_members": len(member_forecasts),
                "stop_epoch": float(np.mean([record["best_epoch"] for record in info])),
            })
        return results

    def on_member(members, info):
        member_forecasts.append(members[-1].predict(X[-1:])[0])
        emit({"type": "partial", "phase": "final", "context_window": context_window,
              "members_done": len(members), "members": settings["ensemble_members"],
              "results": build_results(info)})

    members, info, skipped = _run_members(
        X, y, candidates, channel_fields, settings, context_window, "final", emit, refit=True, on_member=on_member,
    )
    return build_results(info), excluded, _public_info(info), skipped


def _public_info(info):
    return [{key: value for key, value in record.items() if key != "validation_mae_by_stock"} for record in info]
