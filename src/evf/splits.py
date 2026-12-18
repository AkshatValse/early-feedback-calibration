"""Chronological train/val/test assignment and purging of origins whose target window crosses a split.

Both public functions are pure. Split ranges come from ``configs/base.yaml`` ``splits`` as
``{name: [start_date, end_date]}`` with INCLUSIVE UTC calendar dates: a timestamp belongs to a split iff
``start_date 00:00:00 UTC <= t < end_date 00:00:00 UTC + 1 day``. An origin is assigned by the UTC date
of its own close_time. Timestamps outside every configured range (and NaT) get a missing label.

Purging (CLAUDE.md rule 2): an origin is kept only if it has a split and the close_time of its window end
bar k+H falls in the SAME split. Nested windows make the longest horizon's mask the intersection of all
per-horizon masks; that mask is the shared one.
"""
from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
import pandas as pd

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
ONE_DAY: pd.Timedelta = pd.Timedelta(days=1)

SplitRanges = dict[str, tuple[pd.Timestamp, pd.Timestamp]]


def _utc_midnight(value: object, where: str) -> pd.Timestamp:
    """Parse a calendar date (str / date / datetime / Timestamp) to a tz-aware UTC midnight Timestamp."""
    if isinstance(value, (dt.datetime, pd.Timestamp)):
        ts = pd.Timestamp(value)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    elif isinstance(value, dt.date):
        ts = pd.Timestamp(value, tz="UTC")
    elif isinstance(value, str):
        ts = pd.Timestamp(value)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    else:
        raise TypeError(f"{where}: split boundary must be a date string or date, got {type(value).__name__}")
    if ts is pd.NaT or ts != ts.normalize():
        raise ValueError(f"{where}: split boundary must be a calendar date at midnight UTC, got {value!r}")
    return ts


def parse_splits(splits_cfg: Mapping[str, Sequence[object]]) -> SplitRanges:
    """Validate the config and return ``{name: (start_inclusive, end_exclusive)}`` as UTC Timestamps.

    Names must be among SPLIT_NAMES, each range a ``[start, end]`` pair of calendar dates with
    ``start <= end``, and ranges must not overlap.
    """
    if not isinstance(splits_cfg, Mapping) or not splits_cfg:
        raise ValueError("splits config must be a non-empty mapping {name: [start, end]}")
    ranges: SplitRanges = {}
    for name, bounds in splits_cfg.items():
        if name not in SPLIT_NAMES:
            raise ValueError(f"unknown split name {name!r}; expected one of {SPLIT_NAMES}")
        if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence) or len(bounds) != 2:
            raise ValueError(f"split {name!r} must be a [start, end] pair, got {bounds!r}")
        start = _utc_midnight(bounds[0], f"split {name!r} start")
        end_inclusive = _utc_midnight(bounds[1], f"split {name!r} end")
        if start > end_inclusive:
            raise ValueError(f"split {name!r}: start {start.date()} is after end {end_inclusive.date()}")
        ranges[name] = (start, end_inclusive + ONE_DAY)
    ordered = sorted(ranges.items(), key=lambda kv: kv[1][0])
    for (prev_name, (_, prev_end)), (name, (start, _)) in pairwise(ordered):
        if start < prev_end:
            raise ValueError(f"splits {prev_name!r} and {name!r} overlap")
    return ranges


def _to_utc_series(times: pd.Series | pd.DatetimeIndex | Sequence[object]) -> pd.Series:
    """Datetime input as a tz-aware UTC Series (naive input is taken as UTC); a Series keeps its index."""
    series = times if isinstance(times, pd.Series) else pd.Series(pd.DatetimeIndex(times))
    if not pd.api.types.is_datetime64_any_dtype(series):
        raise TypeError(f"expected datetime64 values, got {series.dtype}")
    if series.dt.tz is None:
        return series.dt.tz_localize("UTC")
    return series.dt.tz_convert("UTC")


def assign_split(
    origins_close_time: pd.Series | pd.DatetimeIndex | Sequence[object],
    splits_cfg: Mapping[str, Sequence[object]],
) -> pd.Series:
    """Split label ('train' | 'val' | 'test') per origin from the UTC calendar date of its close_time.

    Returns a Series aligned to the input's index (RangeIndex for non-Series input); timestamps outside
    every configured range, and NaT, get a missing value.
    """
    ranges = parse_splits(splits_cfg)
    times = _to_utc_series(origins_close_time)
    labels = np.full(len(times), None, dtype=object)
    for name, (start, end_exclusive) in ranges.items():
        inside = ((times >= start) & (times < end_exclusive)).to_numpy(dtype=bool)
        labels[inside] = name
    return pd.Series(labels, index=times.index, name="split")


def _aligned(values: pd.Series | Sequence[object], origins: pd.Index, what: str) -> pd.Series:
    """Values as a Series indexed by ``origins``: a Series is reindexed, anything else is positional."""
    if isinstance(values, pd.Series):
        absent = origins.difference(values.index)
        if len(absent):
            raise ValueError(f"{what}: no value for origins {absent[:5].tolist()}")
        return values.reindex(origins)
    if len(values) != len(origins):
        raise ValueError(f"{what}: expected {len(origins)} values, got {len(values)}")
    return pd.Series(values, index=origins)


def _end_times_by_horizon(
    end_bar_close_time: Mapping[int, pd.Series] | pd.DataFrame,
) -> dict[int, pd.Series | Sequence[object]]:
    """Normalise ``{H: close_time of bar k+H}`` (a DataFrame's columns are horizons)."""
    items = end_bar_close_time.items() if isinstance(end_bar_close_time, (pd.DataFrame, Mapping)) else None
    if items is None:
        raise TypeError("end_bar_close_time must be a mapping {horizon: Series} or a DataFrame")
    out: dict[int, pd.Series | Sequence[object]] = {}
    for key, times in items:
        if isinstance(key, bool) or not isinstance(key, (int, np.integer)) or int(key) <= 0:
            raise ValueError(f"horizon keys must be positive ints, got {key!r}")
        out[int(key)] = times
    if not out:
        raise ValueError("end_bar_close_time has no horizons")
    return out


def purge_crossing(
    origins: pd.Index | Sequence[int],
    end_bar_close_time: Mapping[int, pd.Series] | pd.DataFrame,
    split: pd.Series | Sequence[object],
    splits_cfg: Mapping[str, Sequence[object]],
) -> tuple[pd.Series, dict[int, pd.Series]]:
    """Keep masks that drop any origin whose target window end bar falls in a different split.

    ``origins``: origin bar_ids. ``end_bar_close_time``: ``{H: close_time of bar k+H per origin}`` (see
    labels.window_end_close_times), Series indexed by origin bar_id or positional sequences; a DataFrame
    with one column per horizon also works. ``split``: the origins' own labels from assign_split.

    Returns ``(keep, keep_by_horizon)``: ``keep`` is the mask of the LONGEST horizon (equal to the
    intersection of all per-horizon masks), ``keep_by_horizon`` maps each H to its mask. All are boolean
    Series indexed by origin bar_id. An origin with no split, or whose end bar has no split, is dropped.
    """
    idx = pd.Index(origins, name="bar_id")
    if not idx.is_unique:
        raise ValueError("origins must be unique")
    origin_split = _aligned(split, idx, "split")
    keep_by_horizon: dict[int, pd.Series] = {}
    for h, times in sorted(_end_times_by_horizon(end_bar_close_time).items()):
        end_split = assign_split(_aligned(times, idx, f"end_bar_close_time[{h}]"), splits_cfg)
        keep = origin_split.notna() & (end_split == origin_split)
        keep_by_horizon[h] = keep.astype(bool).rename(f"keep_{h}")
    longest = max(keep_by_horizon)
    shared = keep_by_horizon[longest].rename("keep")
    intersection = np.logical_and.reduce([m.to_numpy() for m in keep_by_horizon.values()])
    if not np.array_equal(shared.to_numpy(), intersection):
        raise ValueError("per-horizon keep masks are not nested; end_bar_close_time is inconsistent")
    return shared, keep_by_horizon
