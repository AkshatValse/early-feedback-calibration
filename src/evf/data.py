"""Binance SPOT 5-minute klines: raw zip files -> canonical bar frame (Phase 1, task 1.2).

Source format and the per-file assertions are documented in docs/data_notes.md (sections 3, 4, 8).
Nothing here touches data/processed/test/** (sealed; only scripts/final_eval.py may read it).

Canonical bar frame (output of build_bar_frame, input of everything downstream)
--------------------------------------------------------------------------------
Index: int64 ``bar_id`` = open_time in nanoseconds // BAR_NS, i.e. the number of 5-minute slots since
the epoch. The index covers the FULL grid from the first to the last slot of the loaded range, one row
per slot, strictly contiguous.

Columns: ``open_time``, ``close_time`` (datetime64[ns, UTC]); ``open, high, low, close, volume,
quote_volume, n_trades, taker_buy_base, taker_buy_quote`` (float64, NaN for missing slots);
``missing`` (bool; True for slots absent from every source); ``src_unit`` ('ms' | 'us' | '' for
missing); ``src_file`` (basename of the zip the row came from; '' for missing).

For missing slots ``open_time`` is the slot start and ``close_time`` the nominal slot end minus 1 ns.
For present rows ``close_time`` is the exchange value (open_time + 5 min - 1 unit, or earlier for an
early-closed bar at a halt; qa_report counts those).

Origins: the "close time" that decides whether bar k is an hourly origin is the nominal slot end
(bar_id + 1) * 5 min, which is on a whole hour iff (bar_id + 1) % 12 == 0 (the exchange close_time
ends at ...59.999 and never lands on a whole hour literally).

Dedup: rows from several sources with the same bar_id are reduced to one, daily sources winning over
monthly ones (docs/data_notes.md section 7). Counts and disagreements are stored in ``frame.attrs``.
"""
from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------- constants
BAR_MINUTES = 5
BAR_NS = BAR_MINUTES * 60 * 1_000_000_000          # 300_000_000_000 ns per bar
BARS_PER_HOUR = 60 // BAR_MINUTES                  # 12
BARS_PER_DAY = 24 * BARS_PER_HOUR                  # 288
INTERVAL = f"{BAR_MINUTES}m"

#: Column order of a Binance kline CSV row (docs/data_notes.md section 3).
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_asset_volume",
    "number_of_trades", "taker_buy_base_volume", "taker_buy_quote_volume", "ignore",
]
#: Raw Binance name -> canonical name.
RENAME = {
    "quote_asset_volume": "quote_volume",
    "number_of_trades": "n_trades",
    "taker_buy_base_volume": "taker_buy_base",
    "taker_buy_quote_volume": "taker_buy_quote",
}
NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume", "quote_volume", "n_trades",
                   "taker_buy_base", "taker_buy_quote"]
BAR_FRAME_COLUMNS = ["open_time", "close_time", *NUMERIC_COLUMNS, "missing", "src_unit", "src_file"]

#: Nanoseconds per source unit and the bar length / expected close - open span in each unit.
NS_PER_UNIT = {"ms": 1_000_000, "us": 1_000}
BAR_LENGTH_IN_UNIT = {"ms": BAR_MINUTES * 60 * 1_000, "us": BAR_MINUTES * 60 * 1_000_000}
EXPECTED_SPAN = {u: n - 1 for u, n in BAR_LENGTH_IN_UNIT.items()}   # 299_999 ms / 299_999_999 us

#: Accepted magnitude windows for an epoch open_time (docs/data_notes.md section 4): 13-digit ms for
#: 2017-2100 lie in [1.48e12, 4.1e12], 16-digit us in [1.48e15, 4.1e15]. Everything else is rejected.
MS_RANGE = (10**12, 10**13)        # [lo, hi)
US_RANGE = (10**15, 10**16)        # [lo, hi]
US_THRESHOLD = 10**14              # the contract's rule: 'us' if open_time >= 1e14 else 'ms'

SOURCE_PRIORITY = {"daily": 0, "monthly": 1, "unknown": 2}   # lower wins on duplicate bar_id
_DAILY_RE = re.compile(r"^(?P<symbol>[A-Z0-9]+)-(?P<interval>[0-9]+[a-z]+)-(?P<date>\d{4}-\d{2}-\d{2})\.zip$")
_MONTHLY_RE = re.compile(r"^(?P<symbol>[A-Z0-9]+)-(?P<interval>[0-9]+[a-z]+)-(?P<date>\d{4}-\d{2})\.zip$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SHA_CHUNK = 1 << 20


# --------------------------------------------------------------------------------------- units
def detect_unit(open_time: int) -> str:
    """Return 'ms' or 'us' for an epoch open_time by magnitude; raise ValueError outside both windows."""
    t = int(open_time)
    if MS_RANGE[0] <= t < MS_RANGE[1]:
        return "ms"
    if US_RANGE[0] <= t <= US_RANGE[1]:
        return "us"
    raise ValueError(
        f"open_time {t} is outside the accepted windows [1e12, 1e13) ms and [1e15, 1e16] us "
        "(docs/data_notes.md section 4)"
    )


def detect_unit_array(open_times: np.ndarray, src: str = "") -> str:
    """Unit shared by every value of ``open_times``; ValueError if any value is rejected or units mix."""
    t = np.asarray(open_times, dtype=np.int64)
    if t.size == 0:
        raise ValueError(f"{src}: empty file")
    is_ms = (t >= MS_RANGE[0]) & (t < MS_RANGE[1])
    is_us = (t >= US_RANGE[0]) & (t <= US_RANGE[1])
    bad = ~(is_ms | is_us)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"{src}: open_time {int(t[i])} at row {i} is outside the ms/us windows")
    if is_ms.all():
        return "ms"
    if is_us.all():
        return "us"
    raise ValueError(f"{src}: mixed timestamp units in one file ({int(is_ms.sum())} ms rows, "
                     f"{int(is_us.sum())} us rows)")


# --------------------------------------------------------------------------------------- file names
def parse_kline_name(name: str) -> dict[str, str]:
    """Split 'SYMBOL-5m-YYYY-MM[-DD].zip' into symbol, interval, date, kind ('daily'|'monthly'|'unknown')."""
    base = Path(name).name
    m = _DAILY_RE.match(base)
    if m:
        return {**m.groupdict(), "kind": "daily"}
    m = _MONTHLY_RE.match(base)
    if m:
        return {**m.groupdict(), "kind": "monthly"}
    return {"symbol": "", "interval": "", "date": "", "kind": "unknown"}


# --------------------------------------------------------------------------------------- reading
def _read_csv_member(path: Path) -> bytes:
    with zipfile.ZipFile(path) as zf:
        members = [n for n in zf.namelist() if not n.endswith("/")]
        if len(members) != 1:
            raise ValueError(f"{path.name}: expected exactly one CSV member in the zip, found {members}")
        return zf.read(members[0])


def _first_field_is_numeric(data: bytes) -> bool:
    first_line = data.split(b"\n", 1)[0].strip()
    first_field = first_line.split(b",", 1)[0].strip()
    try:
        float(first_field)
    except ValueError:
        return False
    return True


def read_kline_zip(path: str | Path, allow_short_bars: bool = False) -> pd.DataFrame:
    """Parse one Binance kline zip into raw rows with UTC timestamps and a ``src_unit`` column.

    Checks (ValueError with the file name on failure): 12 columns; one timestamp unit per file by
    magnitude; open_time aligned to the 5-minute grid and strictly increasing (no duplicates);
    close_time - open_time == 299_999 (ms) or 299_999_999 (us). The last check is relaxed to a count
    when ``allow_short_bars`` is True, so that the known early-closed halt bar (2023-03-24 12:35,
    docs/data_notes.md section 6) can be loaded and reported by qa_report instead of rejected.
    A header row (first field non-numeric) is skipped.

    Returns columns: open_time, close_time (datetime64[ns, UTC]), the nine canonical numerics, ignore,
    open_time_raw, close_time_raw (int64, source units), src_unit, src_file, src_kind.
    ``frame.attrs`` carries symbol, interval, kind, path and n_short_bars.
    """
    path = Path(path)
    name = path.name
    data = _read_csv_member(path)
    skip = 0 if _first_field_is_numeric(data) else 1
    raw = pd.read_csv(io.BytesIO(data), header=None, skiprows=skip)
    if raw.shape[1] != len(KLINE_COLUMNS):
        raise ValueError(f"{name}: expected {len(KLINE_COLUMNS)} columns, found {raw.shape[1]}")
    raw.columns = KLINE_COLUMNS
    for col in ("open_time", "close_time"):
        if not pd.api.types.is_integer_dtype(raw[col]):
            raise ValueError(f"{name}: column {col} is not integer-valued")

    open_raw = raw["open_time"].to_numpy(dtype=np.int64)
    close_raw = raw["close_time"].to_numpy(dtype=np.int64)
    unit = detect_unit_array(open_raw, src=name)
    bar_len = BAR_LENGTH_IN_UNIT[unit]
    misaligned = np.flatnonzero(open_raw % bar_len != 0)
    if misaligned.size:
        i = int(misaligned[0])
        raise ValueError(f"{name}: open_time {int(open_raw[i])} at row {i} is not on the 5-minute grid")
    steps = np.diff(open_raw)
    if (steps <= 0).any():
        i = int(np.flatnonzero(steps <= 0)[0])
        raise ValueError(f"{name}: open_time is not strictly increasing at row {i + 1} "
                         f"({int(open_raw[i])} -> {int(open_raw[i + 1])}); duplicate or unsorted rows")
    span = close_raw - open_raw
    short = np.flatnonzero(span != EXPECTED_SPAN[unit])
    if short.size and not allow_short_bars:
        i = int(short[0])
        raise ValueError(f"{name}: close_time - open_time = {int(span[i])} at row {i}, expected "
                         f"{EXPECTED_SPAN[unit]} ({unit}); pass allow_short_bars=True to load anyway")

    ns = NS_PER_UNIT[unit]
    out = pd.DataFrame(index=raw.index)
    out["open_time"] = pd.to_datetime(open_raw * ns, unit="ns", utc=True)
    out["close_time"] = pd.to_datetime(close_raw * ns, unit="ns", utc=True)
    for src_col in KLINE_COLUMNS[1:6] + KLINE_COLUMNS[7:]:
        out[RENAME.get(src_col, src_col)] = pd.to_numeric(raw[src_col], errors="raise").astype("float64")
    out["open_time_raw"] = open_raw
    out["close_time_raw"] = close_raw
    out["src_unit"] = unit
    out["src_file"] = name
    meta = parse_kline_name(name)
    out["src_kind"] = meta["kind"]
    out.attrs.update({"symbol": meta["symbol"], "interval": meta["interval"], "kind": meta["kind"],
                      "path": str(path), "src_unit": unit, "n_short_bars": int(short.size)})
    return out


# --------------------------------------------------------------------------------------- building
def _ns_int(ts: pd.Series) -> np.ndarray:
    return ts.dt.as_unit("ns").astype("int64").to_numpy()


def _parse_bound(value: str | pd.Timestamp | None, is_end: bool) -> int | None:
    """UTC bound in ns. A bare date (10 characters) used as ``end`` includes that whole UTC day."""
    if value is None:
        return None
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    if is_end and isinstance(value, str) and len(value.strip()) <= 10:
        ts = ts + pd.Timedelta(days=1)
        return int(ts.value) - 1
    return int(ts.value)


def source_disagreements(raw: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Rows whose bar_id appears in several sources with different numeric values.

    ``raw`` is a concatenation of read_kline_zip outputs with a ``bar_id`` column. Returns one row per
    (bar_id, dropped source) with the kept and dropped values of the first differing column.
    """
    columns = columns or NUMERIC_COLUMNS
    order = raw["src_kind"].map(SOURCE_PRIORITY).fillna(SOURCE_PRIORITY["unknown"]).astype(int)
    ordered = raw.assign(_prio=order).sort_values(["bar_id", "_prio", "src_file"], kind="stable")
    kept = ordered.drop_duplicates("bar_id", keep="first")
    dropped = ordered[ordered.duplicated("bar_id", keep="first")]
    if dropped.empty:
        return pd.DataFrame(columns=["bar_id", "open_time", "kept_file", "dropped_file", "column",
                                     "kept_value", "dropped_value"])
    k = kept.set_index("bar_id")
    rows = []
    for _, d in dropped.iterrows():
        kr = k.loc[d["bar_id"]]
        for col in columns:
            a, b = kr[col], d[col]
            if not ((pd.isna(a) and pd.isna(b)) or a == b):
                rows.append({"bar_id": int(d["bar_id"]), "open_time": d["open_time"],
                             "kept_file": kr["src_file"], "dropped_file": d["src_file"], "column": col,
                             "kept_value": a, "dropped_value": b})
                break
    return pd.DataFrame(rows)


def build_bar_frame(raw_frames: list[pd.DataFrame], start: str | None = None,
                    end: str | None = None) -> pd.DataFrame:
    """Combine raw frames (read_kline_zip outputs) into the canonical bar frame on the full 5-min grid.

    ``start``/``end`` are UTC bounds on open_time (inclusive; a bare date as ``end`` includes the whole
    day). When given, the grid spans exactly the requested range, so data that does not reach the
    bounds shows up as missing slots. Without them the grid spans the loaded data.
    Duplicate bar_ids are resolved daily > monthly > unknown, then by file name; counts and the
    daily-vs-monthly disagreements go to ``frame.attrs['dedup']``.
    """
    if not raw_frames:
        raise ValueError("build_bar_frame needs at least one raw frame")
    symbols = {f.attrs.get("symbol", "") for f in raw_frames}
    if len(symbols) > 1:
        raise ValueError(f"raw frames mix symbols: {sorted(symbols)}")
    raw = pd.concat(raw_frames, ignore_index=True)
    raw["bar_id"] = _ns_int(raw["open_time"]) // BAR_NS

    n_dup_rows = int(raw["bar_id"].duplicated().sum())                       # rows dropped by dedup
    n_dup_ids = int(raw["bar_id"].duplicated(keep=False).sum()) - n_dup_rows  # distinct bar_ids affected
    disagree = source_disagreements(raw)
    order = raw["src_kind"].map(SOURCE_PRIORITY).fillna(SOURCE_PRIORITY["unknown"]).astype(int)
    kept = (raw.assign(_prio=order).sort_values(["bar_id", "_prio", "src_file"], kind="stable")
            .drop_duplicates("bar_id", keep="first").drop(columns="_prio"))

    lo = _parse_bound(start, is_end=False)
    hi = _parse_bound(end, is_end=True)
    first_bar = int(kept["bar_id"].min()) if lo is None else -(-lo // BAR_NS)
    last_bar = int(kept["bar_id"].max()) if hi is None else hi // BAR_NS
    if last_bar < first_bar:
        raise ValueError(f"empty range: start={start!r} end={end!r}")
    kept = kept[(kept["bar_id"] >= first_bar) & (kept["bar_id"] <= last_bar)].set_index("bar_id")

    grid = np.arange(first_bar, last_bar + 1, dtype=np.int64)
    index = pd.Index(grid, name="bar_id")
    present = kept.reindex(index)
    frame = pd.DataFrame(index=index)
    frame["open_time"] = pd.to_datetime(grid * BAR_NS, unit="ns", utc=True)
    nominal_close = (frame["open_time"] + pd.Timedelta(BAR_NS - 1, unit="ns")).to_numpy()
    close = present["close_time"]
    frame["close_time"] = close.where(close.notna(), nominal_close).astype("datetime64[ns, UTC]")
    for col in NUMERIC_COLUMNS:
        frame[col] = present[col].astype("float64")
    frame["missing"] = ~index.isin(kept.index)
    frame["src_unit"] = present["src_unit"].fillna("").astype("str")
    frame["src_file"] = present["src_file"].fillna("").astype("str")
    frame = frame[BAR_FRAME_COLUMNS]

    frame.attrs["symbol"] = next(iter(symbols))
    frame.attrs["sources"] = sorted({str(f.attrs.get("path", "")) for f in raw_frames})
    frame.attrs["dedup"] = {
        "n_duplicate_bar_ids": n_dup_ids,
        "n_rows_dropped": n_dup_rows,
        "n_disagreeing": len(disagree),
        "disagreements": [
            {**rec, "open_time": pd.Timestamp(rec["open_time"]).isoformat()}   # JSON-friendly
            for rec in disagree.to_dict("records")
        ],
    }
    return frame


# --------------------------------------------------------------------------------------- derived series
def add_returns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with r_k = log(close_k / close_{k-1}) and x_k = r_k**2 (NaN if k or k-1 is missing)."""
    out = frame.copy()
    close = out["close"].to_numpy(dtype="float64")
    missing = out["missing"].to_numpy(dtype=bool)
    r = np.full(len(out), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = np.log(close[1:] / close[:-1])
    bad = missing.copy()
    bad[1:] |= missing[:-1]
    bad |= ~np.isfinite(r)
    r[bad] = np.nan
    out["r"] = r
    out["x"] = r ** 2
    return out


def origin_mask(frame: pd.DataFrame, stride_bars: int = BARS_PER_HOUR) -> pd.Series:
    """True at bars whose nominal slot end (bar_id + 1) * 5 min is a multiple of ``stride_bars`` slots.

    With the default stride of 12 this is the last bar of each UTC clock hour (the grid is
    epoch-aligned). The mask is defined on the grid, so missing slots can be origins too; their
    features are NaN and downstream code drops them.
    """
    if stride_bars <= 0:
        raise ValueError("stride_bars must be positive")
    ids = frame.index.to_numpy(dtype=np.int64)
    return pd.Series((ids + 1) % stride_bars == 0, index=frame.index, name="is_origin")


# --------------------------------------------------------------------------------------- QA
def _utc_date_strings(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    return pd.Series(ts).dt.strftime("%Y-%m-%d").to_numpy()


def missing_runs(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Contiguous runs of missing slots as dicts with bar ids, UTC start/end (open_time of the first and
    last missing slot), the number of bars and the UTC dates touched."""
    missing = frame["missing"].to_numpy(dtype=bool)
    if not missing.any():
        return []
    ids = frame.index.to_numpy(dtype=np.int64)
    edges = np.diff(np.concatenate(([0], missing.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    open_time = frame["open_time"]
    runs = []
    for s, e in zip(starts, ends):
        dates = sorted(set(_utc_date_strings(open_time.iloc[s:e + 1])))
        runs.append({"start_bar_id": int(ids[s]), "end_bar_id": int(ids[e]),
                     "start": open_time.iloc[s].isoformat(), "end": open_time.iloc[e].isoformat(),
                     "n_bars": int(e - s + 1), "dates": dates})
    return runs


def qa_report(frame: pd.DataFrame, known_gap_dates: list[str]) -> dict[str, Any]:
    """QA assertions of docs/data_notes.md section 8 on a canonical bar frame (pure, returns a dict).

    Keys: n_bars, n_present, n_missing, start, end, symbol, rows_per_day_violations (days with
    != 288 present rows), span_violations (present rows with close - open != 5 min - 1 unit), gaps
    (missing_runs with a ``known`` flag), gap_days, unknown_gap_days, known_gap_days_without_gaps,
    unit_counts, duplicate_counts (from frame.attrs['dedup']), zero_volume_count, ok.
    """
    known = set(known_gap_dates)
    present = ~frame["missing"].to_numpy(dtype=bool)
    open_time = frame["open_time"]
    dates_all = _utc_date_strings(open_time)

    # rows per UTC day
    day_index = pd.Index(dates_all, name="date")
    per_day = pd.DataFrame({"present": present.astype(int), "slots": 1}, index=day_index).groupby(level=0).sum()
    first_day, last_day = dates_all[0], dates_all[-1]
    rows_violations = [
        {"date": d, "n_present": int(row.present), "grid_slots": int(row.slots),
         "edge": d in (first_day, last_day) and int(row.slots) < BARS_PER_DAY,
         "in_known_gap_dates": d in known}
        for d, row in per_day.iterrows() if int(row.present) != BARS_PER_DAY
    ]

    # close - open span on present rows, per source unit
    open_ns = _ns_int(open_time)
    close_ns = _ns_int(frame["close_time"])
    units = frame["src_unit"].to_numpy()
    expected_ns = np.zeros(len(frame), dtype=np.int64)
    for u, span in EXPECTED_SPAN.items():
        expected_ns[units == u] = span * NS_PER_UNIT[u]
    bad_span = present & (close_ns - open_ns != expected_ns)
    span_violations = [
        {"bar_id": int(frame.index[i]), "open_time": open_time.iloc[i].isoformat(),
         "close_time": frame["close_time"].iloc[i].isoformat(),
         "span_ns": int(close_ns[i] - open_ns[i]), "expected_ns": int(expected_ns[i]),
         "src_file": str(frame["src_file"].iloc[i])}
        for i in np.flatnonzero(bad_span)
    ]

    # gaps
    gaps = missing_runs(frame)
    for g in gaps:
        g["known"] = all(d in known for d in g["dates"])
    gap_days: dict[str, dict[str, Any]] = {}
    missing_dates = dates_all[~present]
    for d, n in zip(*np.unique(missing_dates, return_counts=True)):
        gap_days[str(d)] = {"n_missing": int(n), "known": str(d) in known}
    unknown_gap_days = sorted(d for d, v in gap_days.items() if not v["known"])
    in_range_known = [d for d in sorted(known) if first_day <= d <= last_day]
    known_without_gaps = [d for d in in_range_known if d not in gap_days]

    unit_counts = {u: int(((units == u) & present).sum()) for u in NS_PER_UNIT}
    dedup = frame.attrs.get("dedup", {})
    duplicate_counts = {"n_duplicate_bar_ids": int(dedup.get("n_duplicate_bar_ids", 0)),
                        "n_rows_dropped": int(dedup.get("n_rows_dropped", 0)),
                        "n_disagreeing": int(dedup.get("n_disagreeing", 0))}
    volume = frame["volume"].to_numpy(dtype="float64")
    zero_volume = int(np.sum(present & (volume == 0)))

    return {
        "symbol": frame.attrs.get("symbol", ""),
        "n_bars": len(frame), "n_present": int(present.sum()), "n_missing": int((~present).sum()),
        "start": open_time.iloc[0].isoformat(), "end": open_time.iloc[-1].isoformat(),
        "rows_per_day_violations": rows_violations,
        "span_violations": span_violations,
        "gaps": gaps, "gap_days": gap_days, "unknown_gap_days": unknown_gap_days,
        "known_gap_days_without_gaps": known_without_gaps,
        "unit_counts": unit_counts, "duplicate_counts": duplicate_counts,
        "zero_volume_count": zero_volume,
        "ok": not unknown_gap_days and not span_violations
              and all(v["edge"] or v["in_known_gap_dates"] for v in rows_violations),
    }


# --------------------------------------------------------------------------------------- checksums
def sha256_of_file(path: str | Path) -> str:
    """Lower-case hex SHA-256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_SHA_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_checksum_text(text: str) -> tuple[str, str | None]:
    """Parse sha256sum output '<64 hex>  <filename>' (filename optional, trailing newline optional)."""
    parts = text.strip().split()
    if not parts or not _HEX64_RE.match(parts[0]):
        raise ValueError(f"malformed CHECKSUM content: {text[:80]!r}")
    name = parts[1] if len(parts) > 1 else None
    if name is not None:
        name = name.lstrip("*")   # sha256sum --binary marker
    return parts[0].lower(), name


def verify_checksum(zip_path: str | Path, checksum_path: str | Path) -> bool:
    """True iff the zip's SHA-256 equals the CHECKSUM file's digest and the file name (if given) matches."""
    zip_path = Path(zip_path)
    text = Path(checksum_path).read_bytes().decode("utf-8", errors="replace")
    expected, name = parse_checksum_text(text)
    if name is not None and Path(name).name != zip_path.name:
        return False
    return sha256_of_file(zip_path) == expected
