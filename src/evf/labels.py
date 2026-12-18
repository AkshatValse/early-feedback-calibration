"""Forward-window labels: cumulative realized variance over bars k+1 .. k+H.

Input is the canonical bar frame (data contract in docs/data_notes.md and src/evf/data.py): indexed by
int64 ``bar_id`` (5-minute slots since the epoch, one row per slot over the FULL grid), with the squared
log-return ``x`` (NaN when bar k or k-1 is missing) and the ``missing`` flag. A forecast issued at origin
k targets the window (k, k+H]:

    y_H(k) = sum_{j=1}^{H} x_{k+j}

Bar k itself never enters y_H(k) (anti-leakage; tests/test_labels.py pins this). A window that contains a
missing bar, or that runs past the end of the loaded frame, is void: ``void_H`` is True and ``y_H`` is
NaN. ``y_H`` is also NaN whenever any increment in the window is NaN; because ``x_{k+1}`` is undefined
when bar k is missing, an origin that is itself a missing slot gets ``y_H = NaN`` with ``void_H = False``
(no feature can be computed there either, so such origins never reach a model).

Column names per horizon H (bars): ``y_H``, ``void_H``, ``log_y_H`` (see ``label_names``).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

#: Nanoseconds per 5-minute bar; ``bar_id = open_time_ns // BAR_NS`` in the data contract.
BAR_NS: int = 300_000_000_000
BAR_DURATION: pd.Timedelta = pd.Timedelta(BAR_NS, unit="ns")

REQUIRED_COLUMNS: tuple[str, ...] = ("x", "missing")


def label_names(horizon_bars: int) -> tuple[str, str, str]:
    """Column names ``(y_H, void_H, log_y_H)`` for a horizon of ``horizon_bars`` bars."""
    h = int(horizon_bars)
    return f"y_{h}", f"void_{h}", f"log_y_{h}"


def check_horizons(horizons_bars: Sequence[int]) -> list[int]:
    """Validate horizons: non-empty, positive integers, no duplicates. Returns them as ints, in order."""
    if isinstance(horizons_bars, (str, bytes)) or not isinstance(horizons_bars, Sequence):
        raise TypeError("horizons_bars must be a sequence of positive ints")
    horizons: list[int] = []
    for h in horizons_bars:
        if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or int(h) <= 0:
            raise ValueError(f"horizon must be a positive int, got {h!r}")
        horizons.append(int(h))
    if not horizons:
        raise ValueError("horizons_bars must not be empty")
    if len(set(horizons)) != len(horizons):
        raise ValueError(f"duplicate horizons: {horizons}")
    return horizons


def validate_bar_frame(frame: pd.DataFrame, required: Sequence[str] = REQUIRED_COLUMNS) -> None:
    """Check the canonical-frame invariants this module relies on.

    The index must be integer, unique, strictly increasing by exactly 1 (full grid, one row per slot), and
    the ``required`` columns must be present.
    """
    idx = frame.index
    if not pd.api.types.is_integer_dtype(idx.dtype):
        raise TypeError(f"frame index (bar_id) must be integer, got {idx.dtype}")
    if len(idx) > 1:
        steps = np.diff(idx.to_numpy(dtype=np.int64))
        if not np.all(steps == 1):
            bad = int(np.flatnonzero(steps != 1)[0])
            raise ValueError(
                f"frame index must be a contiguous bar_id grid; first break after bar_id {idx[bad]} "
                f"(step {steps[bad]})"
            )
    missing_cols = [c for c in required if c not in frame.columns]
    if missing_cols:
        raise KeyError(f"frame lacks required columns {missing_cols}; run add_returns first")


def check_origins(frame: pd.DataFrame, origins: Sequence[int] | pd.Index) -> pd.Index:
    """Return ``origins`` as a unique int64 Index named bar_id, all of which lie inside ``frame``."""
    idx = pd.Index(origins)
    if len(idx) and not pd.api.types.is_integer_dtype(idx.dtype):
        raise TypeError(f"origins must be integer bar_ids, got {idx.dtype}")
    idx = idx.astype(np.int64).rename("bar_id")
    if not idx.is_unique:
        raise ValueError("origins must be unique")
    if len(idx) and len(frame.index):
        lo, hi = int(frame.index[0]), int(frame.index[-1])
        outside = idx[(idx < lo) | (idx > hi)]
        if len(outside):
            raise ValueError(f"origins not in frame: {outside[:5].tolist()} (frame covers {lo}..{hi})")
    elif len(idx):
        raise ValueError("origins given for an empty frame")
    return idx


def window_sums(values: np.ndarray, start_pos: np.ndarray, horizon: int) -> np.ndarray:
    """Sum of ``values`` over positions (p, p+H] for each start position p.

    NaN if any value in the window is NaN or the window runs past the end of ``values``. Each window is
    summed directly (not as a difference of cumulative sums), so a long series does not lose precision.
    """
    vals = np.asarray(values, dtype=np.float64)
    pos = np.asarray(start_pos, dtype=np.int64)
    n = vals.shape[0]
    out = np.full(pos.shape[0], np.nan, dtype=np.float64)
    inside = (pos >= 0) & (pos + horizon <= n - 1)
    if inside.any():
        all_sums = sliding_window_view(vals, horizon).sum(axis=1)  # all_sums[i] = sum vals[i : i+H]
        out[inside] = all_sums[pos[inside] + 1]
    return out


def window_any(flags: np.ndarray, start_pos: np.ndarray, horizon: int) -> np.ndarray:
    """True where any flag in positions (p, p+H] is set, or the window runs past the end of ``flags``."""
    fl = np.asarray(flags, dtype=bool)
    pos = np.asarray(start_pos, dtype=np.int64)
    n = fl.shape[0]
    out = np.ones(pos.shape[0], dtype=bool)
    inside = (pos >= 0) & (pos + horizon <= n - 1)
    if inside.any():
        all_any = sliding_window_view(fl, horizon).any(axis=1)
        out[inside] = all_any[pos[inside] + 1]
    return out


def safe_log(values: np.ndarray) -> np.ndarray:
    """Natural log without runtime warnings: NaN -> NaN, 0 -> -inf. Negative input is an upstream bug."""
    vals = np.asarray(values, dtype=np.float64)
    if np.any(vals < 0):
        raise ValueError("negative cumulative variance: increments x must be >= 0")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(vals)


def make_labels(
    frame: pd.DataFrame, origins: Sequence[int] | pd.Index, horizons_bars: Sequence[int]
) -> pd.DataFrame:
    """Labels for every origin and horizon, indexed by origin bar_id (in the order given).

    For each H in ``horizons_bars``: ``y_H`` = sum of ``x`` over bars k+1 .. k+H (NaN if any increment is
    NaN, i.e. any bar in the window is missing); ``void_H`` = True iff a missing bar lies in (k, k+H] or
    the window runs past the last bar of ``frame``; ``log_y_H`` = log(y_H).
    """
    horizons = check_horizons(horizons_bars)
    validate_bar_frame(frame, REQUIRED_COLUMNS)
    idx = check_origins(frame, origins)
    pos = idx.to_numpy(dtype=np.int64) - (int(frame.index[0]) if len(frame.index) else 0)
    x = frame["x"].to_numpy(dtype=np.float64)
    missing = frame["missing"].to_numpy(dtype=bool)

    columns: dict[str, np.ndarray] = {}
    for h in horizons:
        y_name, void_name, log_name = label_names(h)
        void = window_any(missing, pos, h)
        y = window_sums(x, pos, h)
        y[void] = np.nan
        columns[y_name] = y
        columns[void_name] = void
        columns[log_name] = safe_log(y)
    return pd.DataFrame(columns, index=idx)


def window_end_close_time(origin_close_time: pd.Series, horizon_bars: int) -> pd.Series:
    """close_time of the window end bar k+H for each origin: ``close_time_k + H * BAR_DURATION``.

    Computed arithmetically from the full-grid contract, so it is defined even when bar k+H lies past the
    end of the loaded frame. Index is preserved (origin bar_id).
    """
    if not pd.api.types.is_datetime64_any_dtype(origin_close_time):
        raise TypeError(f"origin_close_time must be datetime64, got {origin_close_time.dtype}")
    h = check_horizons([horizon_bars])[0]
    out = origin_close_time + h * BAR_DURATION
    return out.rename(f"end_close_time_{h}")


def window_end_close_times(origin_close_time: pd.Series, horizons_bars: Sequence[int]) -> dict[int, pd.Series]:
    """``{H: window_end_close_time(origin_close_time, H)}`` for every horizon; input to purge_crossing."""
    return {h: window_end_close_time(origin_close_time, h) for h in check_horizons(horizons_bars)}
