"""Origin-aligned features from the canonical 5-minute bar frame (Phase 1, task 1.4).

Input: the canonical bar frame produced by ``evf.data`` (index ``bar_id`` = open_time_ns // 300e9, one
row per 5-minute slot over the FULL grid, ``missing`` flag, NaN numerics on missing rows). Output: one row
per forecast origin with the columns in ``FEATURE_COLUMNS``.

No look-ahead, by construction: every quantity at origin k is a fixed-length pandas rolling window that
ends at row k inclusive (``closed="right"``) over a frame whose rows are consecutive slots; nothing is
centred, shifted backwards, or forward-filled across k. Clock features use the issue time of origin k,
i.e. the slot end ``(bar_id + 1) * 5 min``, which lies on the whole hour for hourly origins.

Missing-bar policy (documented choice, see ``trailing_sum``): a trailing sum skips NaN entries and is
itself NaN when (i) the window is not fully inside the frame, or (ii) the number of NaN entries in the
window exceeds ``max_missing_frac * window``. For return-based features the NaN entries are the
*unobserved increments* (``x`` is NaN at a missing bar AND at the bar after it, since r_k needs
close_{k-1}); this is at least as conservative as counting ``missing`` flags. ``n_missing_lookback_7d``
counts ``missing`` flags, with bars before the start of the frame counted as missing.

Returns: if the frame already carries the contract columns ``r`` and ``x`` (``evf.data.add_returns``)
they are used as-is; otherwise they are computed here with the same definition
(r_k = log(close_k / close_{k-1}), NaN if bar k or k-1 is missing; x_k = r_k ** 2).
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

BAR_MINUTES = 5
BAR_NS = BAR_MINUTES * 60 * 10**9
BARS_PER_HOUR = 60 // BAR_MINUTES
BARS_PER_DAY = 24 * BARS_PER_HOUR

# Trailing-window lengths in bars, keyed by the label used in cfg['max_missing_frac'].
WINDOW_BARS: dict[str, int] = {
    "1h": BARS_PER_HOUR,
    "6h": 6 * BARS_PER_HOUR,
    "24h": BARS_PER_DAY,
    "5d": 5 * BARS_PER_DAY,     # Corsi HAR weekly component
    "7d": 7 * BARS_PER_DAY,
    "22d": 22 * BARS_PER_DAY,   # Corsi HAR monthly component
}
# HAR component -> (window label, number of trading days averaged over).
HAR_COMPONENTS: dict[str, tuple[str, int]] = {"har_d": ("24h", 1), "har_w": ("5d", 5), "har_m": ("22d", 22)}

DEFAULT_MAX_MISSING_FRAC: dict[str, float] = {
    "1h": 0.0, "6h": 0.0, "24h": 0.02, "7d": 0.02, "5d": 0.02, "22d": 0.02,
}
DEFAULT_ORIGIN_STRIDE_BARS = BARS_PER_HOUR  # hourly origins (configs/base.yaml: origin_stride_bars)

FEATURE_COLUMNS: tuple[str, ...] = (
    "rv_1h", "rv_6h", "rv_24h", "rv_7d",
    "har_d", "har_w", "har_m",
    "ret_1h", "absret_1h", "logvol_1h", "log_rv_1h",
    "hour_of_day", "day_of_week", "n_missing_lookback_7d",
)
UNSCALED_COLUMNS: tuple[str, ...] = ("hour_of_day", "day_of_week")
REQUIRED_COLUMNS: tuple[str, ...] = ("close", "volume", "missing")


# ----------------------------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------------------------
def resolve_feature_cfg(cfg: Mapping | None) -> dict:
    """Merge ``DEFAULT_*`` <- top-level ``cfg`` keys <- ``cfg['features']`` (if present).

    Recognised keys: ``origin_stride_bars`` (int), ``max_missing_frac`` (float applied to every window,
    or a mapping ``{window label: float}`` overriding individual defaults) and ``bar_minutes`` (must be 5).
    Returns ``{"origin_stride_bars": int, "max_missing_frac": {label: float}}``.
    """
    top = dict(cfg or {})
    nested = dict(top.get("features") or {})
    if int(top.get("bar_minutes", BAR_MINUTES)) != BAR_MINUTES:
        raise NotImplementedError("features are defined for 5-minute bars only (bar_id grid)")

    stride = int(nested.get("origin_stride_bars", top.get("origin_stride_bars", DEFAULT_ORIGIN_STRIDE_BARS)))
    if stride < 1:
        raise ValueError(f"origin_stride_bars must be >= 1, got {stride}")

    raw = nested.get("max_missing_frac", top.get("max_missing_frac"))
    frac = dict(DEFAULT_MAX_MISSING_FRAC)
    if raw is None:
        pass
    elif isinstance(raw, Mapping):
        unknown = set(raw) - set(frac)
        if unknown:
            raise ValueError(f"unknown max_missing_frac window labels {sorted(unknown)}; known: {sorted(frac)}")
        frac.update({k: float(v) for k, v in raw.items()})
    else:
        frac = {k: float(raw) for k in frac}
    for k, v in frac.items():
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"max_missing_frac[{k!r}] must lie in [0, 1], got {v}")
    return {"origin_stride_bars": stride, "max_missing_frac": frac}


# ----------------------------------------------------------------------------------------------
# small building blocks
# ----------------------------------------------------------------------------------------------
def origin_ids(bar_id: pd.Index | np.ndarray, stride_bars: int = DEFAULT_ORIGIN_STRIDE_BARS) -> pd.Index:
    """bar_ids whose slot end ``(bar_id + 1) * 5 min`` is a multiple of ``stride_bars * 5 min``.

    For stride 12 this is the last bar of each clock hour (close on the whole hour), matching
    ``evf.data.origin_mask``; it is computed from ``bar_id`` arithmetic so it never depends on how
    ``close_time`` is formatted.
    """
    ids = pd.Index(np.asarray(bar_id, dtype=np.int64), name="bar_id")
    return ids[(ids.to_numpy() + 1) % int(stride_bars) == 0]


def compute_returns(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(r, x) per the data contract: r_k = log(close_k / close_{k-1}), NaN if bar k or k-1 is missing.

    Assumes the frame is the full consecutive grid (so ``shift(1)`` is the previous slot). Non-positive
    closes are treated as unobserved.
    """
    missing = frame["missing"].astype(bool)
    close = frame["close"].astype("float64").where(~missing)
    close = close.where(close > 0)
    r = np.log(close / close.shift(1))
    return r, r * r


def trailing_sum(values: pd.Series, window: int, max_missing_frac: float) -> pd.Series:
    """Sum of the ``window`` entries ending at each row inclusive (pandas rolling, closed='right').

    NaN entries are skipped. The result is NaN where the window extends before the first row, or where
    the NaN count exceeds ``max_missing_frac * window`` (so ``max_missing_frac = 0`` means any NaN voids
    the window).
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    v = values.astype("float64")
    n_nan = v.isna().astype("float64").rolling(window, min_periods=window, closed="right").sum()
    total = v.fillna(0.0).rolling(window, min_periods=window, closed="right").sum()
    ok = n_nan <= float(max_missing_frac) * window  # NaN n_nan (incomplete window) compares False
    return total.where(ok)


def safe_log(values: pd.Series) -> pd.Series:
    """Natural log; NaN (and no warning) for NaN or non-positive input."""
    v = values.astype("float64")
    return np.log(v.where(v > 0))


def missing_count_lookback(missing: pd.Series, window: int) -> pd.Series:
    """Number of unavailable bars in the trailing ``window`` ending at each row inclusive (int64).

    Bars before the start of the frame count as unavailable, so the count is defined on every row.
    """
    in_frame = missing.astype(bool).astype("float64").rolling(window, min_periods=1, closed="right").sum()
    pre_frame = np.maximum(window - (np.arange(len(missing)) + 1), 0)
    return pd.Series((in_frame.to_numpy() + pre_frame).astype(np.int64), index=missing.index)


def issue_times(bar_id: pd.Index | np.ndarray) -> pd.DatetimeIndex:
    """UTC issue time of origin ``bar_id``: the slot end ``(bar_id + 1) * 5 min``."""
    ids = np.asarray(bar_id, dtype=np.int64)
    return pd.to_datetime((ids + 1) * BAR_NS, unit="ns", utc=True)


# ----------------------------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------------------------
def _validate_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame) or len(frame) == 0:
        raise ValueError("frame must be a non-empty DataFrame")
    if not pd.api.types.is_integer_dtype(frame.index):
        raise ValueError("frame must be indexed by int64 bar_id")
    ids = frame.index.to_numpy(dtype=np.int64)
    if len(ids) > 1 and not np.all(np.diff(ids) == 1):
        raise ValueError("frame must cover the full grid: consecutive bar_id values, one row per slot")
    absent = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if absent:
        raise ValueError(f"frame lacks required columns {absent}")


def _returns(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    if "r" in frame.columns and "x" in frame.columns:
        return frame["r"].astype("float64"), frame["x"].astype("float64")
    return compute_returns(frame)


def make_features(frame: pd.DataFrame, cfg: Mapping | None = None,
                  origins: pd.Index | np.ndarray | None = None) -> pd.DataFrame:
    """Features at each forecast origin, using bars with bar_id <= origin only.

    ``frame``: canonical bar frame over the full grid. ``cfg``: config mapping (see
    ``resolve_feature_cfg``; ``configs/base.yaml`` works as-is). ``origins``: optional explicit origin
    bar_ids (must be rows of ``frame``); default = ``origin_ids(frame.index, origin_stride_bars)``.

    Returns a DataFrame indexed by origin ``bar_id`` with exactly ``FEATURE_COLUMNS``; float64 except
    ``hour_of_day``, ``day_of_week``, ``n_missing_lookback_7d`` (int64). The input is not modified.
    """
    _validate_frame(frame)
    fc = resolve_feature_cfg(cfg)
    mf = fc["max_missing_frac"]

    missing = frame["missing"].astype(bool)
    r, x = _returns(frame)
    volume = frame["volume"].astype("float64").where(~missing)

    sums: dict[str, pd.Series] = {}

    def x_sum(label: str) -> pd.Series:
        if label not in sums:
            sums[label] = trailing_sum(x, WINDOW_BARS[label], mf[label])
        return sums[label]

    cols: dict[str, pd.Series] = {}
    for label in ("1h", "6h", "24h", "7d"):
        cols[f"rv_{label}"] = x_sum(label)
    for name, (label, n_days) in HAR_COMPONENTS.items():
        cols[name] = x_sum(label) / n_days
    cols["ret_1h"] = trailing_sum(r, WINDOW_BARS["1h"], mf["1h"])
    cols["absret_1h"] = cols["ret_1h"].abs()
    cols["logvol_1h"] = safe_log(trailing_sum(volume, WINDOW_BARS["1h"], mf["1h"]))
    cols["log_rv_1h"] = safe_log(cols["rv_1h"])
    cols["n_missing_lookback_7d"] = missing_count_lookback(missing, WINDOW_BARS["7d"])
    all_rows = pd.DataFrame(cols, index=frame.index)

    if origins is None:
        origin_index = origin_ids(frame.index, fc["origin_stride_bars"])
    else:
        origin_index = pd.Index(np.asarray(origins, dtype=np.int64), name="bar_id")
        if not origin_index.isin(frame.index).all():
            raise ValueError("every origin must be a bar_id present in frame")

    out = all_rows.loc[origin_index].copy()
    out.index = pd.Index(origin_index.to_numpy(), name="bar_id")
    t = issue_times(origin_index)
    out["hour_of_day"] = t.hour.to_numpy().astype(np.int64)
    out["day_of_week"] = t.dayofweek.to_numpy().astype(np.int64)
    return out[list(FEATURE_COLUMNS)]


# ----------------------------------------------------------------------------------------------
# scaling (statistics from the masked = training rows only)
# ----------------------------------------------------------------------------------------------
def _as_mask(mask, index: pd.Index) -> np.ndarray:
    if isinstance(mask, pd.Series):
        if not mask.index.equals(index):
            if not index.isin(mask.index).all():
                raise ValueError("mask Series must cover every row of features")
            mask = mask.reindex(index)
        arr = mask.to_numpy()
    else:
        arr = np.asarray(mask)
    if arr.shape != (len(index),):
        raise ValueError(f"mask must have one entry per row ({len(index)}), got shape {arr.shape}")
    if pd.isna(arr).any():
        raise ValueError("mask contains NaN")
    return arr.astype(bool)


def fit_scaler(features: pd.DataFrame, mask) -> dict:
    """Per-column mean/std (ddof=0, NaN-skipping) over the rows where ``mask`` is True only.

    ``UNSCALED_COLUMNS`` are excluded. A column with no finite masked value gets mean 0, std 1; a column
    with zero or non-finite std gets std 1 (centred only). The result is JSON-serialisable so it can be
    logged with the run.
    """
    m = _as_mask(mask, features.index)
    cols = [c for c in features.columns if c not in UNSCALED_COLUMNS]
    sub = features.loc[m, cols].astype("float64")
    n_finite = sub.notna().sum()
    mean = sub.mean(skipna=True).where(n_finite > 0, 0.0)
    std = sub.std(ddof=0, skipna=True)
    std = std.where((n_finite > 0) & np.isfinite(std) & (std > 0), 1.0)
    return {
        "columns": cols,
        "mean": {c: float(mean[c]) for c in cols},
        "std": {c: float(std[c]) for c in cols},
        "n_finite": {c: int(n_finite[c]) for c in cols},
        "n_rows": int(m.sum()),
        "ddof": 0,
        "unscaled": list(UNSCALED_COLUMNS),
    }


def apply_scaler(features: pd.DataFrame, scaler: Mapping) -> pd.DataFrame:
    """``(value - mean) / std`` per scaled column; ``UNSCALED_COLUMNS`` are copied untouched.

    Every scalable column of ``features`` must be covered by ``scaler`` (the scaler may cover more).
    """
    to_scale = [c for c in features.columns if c not in UNSCALED_COLUMNS]
    uncovered = [c for c in to_scale if c not in scaler["mean"] or c not in scaler["std"]]
    if uncovered:
        raise ValueError(f"scaler has no statistics for columns {uncovered}")
    out = features.copy()
    for c in to_scale:
        out[c] = (features[c].astype("float64") - float(scaler["mean"][c])) / float(scaler["std"][c])
    return out
