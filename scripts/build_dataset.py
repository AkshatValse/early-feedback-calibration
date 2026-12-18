#!/usr/bin/env python
"""Build the modelling dataset from raw Binance SPOT 5-minute kline zips (Phase 1, task 1.6).

Pipeline per symbol
    <raw>/<symbol>/daily/*.zip  --read_kline_zip-->  build_bar_frame (DAILY files only, the Phase 1
    decision of docs/data_notes.md section 7; the monthly zips under <raw>/<symbol>/monthly/ are loaded
    for the daily-vs-monthly cross-check and never enter the series)  -->  add_returns  -->  hourly
    origins (evf.data.origin_mask; an origin whose own bar is missing is dropped)  -->  features
    (evf.features.make_features, bars <= origin only)  -->  labels for every configured horizon
    (evf.labels.make_labels, bars k+1..k+H)  -->  split by the origin's close_time and purge of every
    origin whose LONGEST-horizon window ends in another split (evf.splits; the shared keep mask).

Outputs (every file is created with open(..., "xb"); nothing is ever overwritten)
    <out>/train.parquet, <out>/val.parquet
        one row per kept origin: symbol, bar_id, close_time, the 14 FEATURE_COLUMNS (unscaled),
        y_H / void_H / log_y_H per horizon, split. Rows whose warm-up features are NaN, whose label
        is void, or whose label window has zero variance (y_H = 0, log_y_H = -inf) are KEPT and
        counted (n_features_ok, n_nonvoid, n_zero_label, n_usable in meta.json; usable = finite
        features AND non-void label AND finite log_y_H); consumers filter on what they need.
    <out>/test/test.parquet       written ONCE. The run refuses (exit 2) if it, any other output, or
                                  <results>/test_manifest.json already exists.
    <out>/bars_train.parquet, <out>/bars_val.parquet
        the per-bar series the online calibrator consumes bar by bar (BARS_COLUMNS: symbol, bar_id,
        open_time, close_time, x = squared log return (NaN at a missing bar and the bar after it),
        missing, src_unit), on the full 5-minute grid. bars_train runs from the raw start (warm-up bars
        before the train split included) to the end of the train split; bars_val from there to the
        sealed cutoff (first day of the test split). NO bar with close_time at or after the cutoff is
        written to either file, and there is no bars_test file (bars_close_time_bounds, slice_bars).
    <out>/scaler.json             evf.features.fit_scaler on TRAIN rows only (+ provenance keys).
    <results>/test_manifest.json  sha256 (of the bytes written), row counts, git SHA, columns.
    <results>/build_dataset/<run_id>/meta.json
                                  git SHA, config (+ sha256), seed, wall time, environment, raw-file
                                  inventory, QA summary, counts per split and symbol, and the counts
                                  against the calendar maxima (proposal: 52,608 / 17,520 / 35,088
                                  pooled over two symbols = hours in 2020-22 / 2023 / 2024-25 x 2).

Sealed test set (CLAUDE.md rule 1): the test rows are serialised in memory, hashed, and written with an
exclusive-create open; this script contains no parquet-reading call and reports nothing about the test
split beyond row counts. Only scripts/final_eval.py may read data/processed/test/**.

The build is deterministic; ``--seed`` is recorded for the results convention and drives nothing.

Usage:
    .venv/bin/python scripts/build_dataset.py --config configs/base.yaml --raw data/raw \
        --out data/processed --results results --seed 0 [--symbols BTCUSDT ETHUSDT]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evf import data as D
from evf.features import FEATURE_COLUMNS, fit_scaler, make_features
from evf.labels import check_horizons, label_names, make_labels, window_end_close_times
from evf.sealed import is_sealed_path, sealed_cutoff
from evf.splits import SPLIT_NAMES, assign_split, parse_splits, purge_crossing

SCRIPT_NAME = "build_dataset"
DEFAULT_CONFIG = ROOT / "configs" / "base.yaml"
DEFAULT_RAW = ROOT / "data" / "raw"
DEFAULT_OUT = ROOT / "data" / "processed"
DEFAULT_RESULTS = ROOT / "results"
DEFAULT_SEED = 0
KINDS = ("daily", "monthly")

#: Relative output paths under --out, keyed by split name (plus the scaler).
OUTPUT_FILES: dict[str, str] = {"train": "train.parquet", "val": "val.parquet", "test": "test/test.parquet"}
#: Per-bar series files under --out, keyed by split name; never a sealed split (no bars_test file).
BARS_FILES: dict[str, str] = {"train": "bars_train.parquet", "val": "bars_val.parquet"}
#: Column order of the bars files (the calibrator-facing series; evf.data.add_returns defines ``x``).
BARS_COLUMNS: tuple[str, ...] = ("symbol", "bar_id", "open_time", "close_time", "x", "missing", "src_unit")
SCALER_FILE = "scaler.json"
TEST_MANIFEST_NAME = "test_manifest.json"
#: Splits for which meta.json records row counts ONLY (sealed; CLAUDE.md rule 1).
SEALED_SPLITS: tuple[str, ...] = ("test",)
TRAIN_SPLIT = "train"
KEY_COLUMNS: tuple[str, ...] = ("symbol", "bar_id", "close_time")
SPLIT_COLUMN = "split"
KEEP_COLUMN = "keep"

EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 2
GIT_TIMEOUT_S = 30.0
MAX_RUN_DIR_SUFFIX = 1000

#: Exchange-halt dates (UTC) with missing 5m bars inside 2020-01-01 .. 2025-12-31, transcribed from the
#: table in docs/data_notes.md section 6 (tests/test_build_dataset.py cross-checks the two).
KNOWN_GAP_DATES: tuple[str, ...] = (
    "2020-02-09", "2020-02-19", "2020-03-04", "2020-04-25", "2020-06-28", "2020-11-30", "2020-12-21",
    "2020-12-25", "2021-02-11", "2021-03-06", "2021-04-20", "2021-04-25", "2021-08-13", "2021-09-29",
    "2023-03-24",
)


# --------------------------------------------------------------------------------------- provenance
def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_info(cwd: Path = ROOT) -> dict[str, Any]:
    """``{"sha": <HEAD or 'unknown'>, "dirty": bool | None}`` via subprocess; never raises."""

    def _git(*cmd: str) -> str | None:
        try:
            res = subprocess.run(["git", *cmd], cwd=cwd, capture_output=True, text=True,
                                 timeout=GIT_TIMEOUT_S, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return res.stdout.strip() if res.returncode == 0 else None

    sha = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {"sha": sha or "unknown", "dirty": None if status is None else bool(status)}


def environment_info() -> dict[str, str]:
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pa.__version__}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_config(path: str | Path) -> dict[str, Any]:
    """Parse a YAML config and check the keys this script needs."""
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, Mapping):
        raise TypeError(f"{path}: config must be a mapping")
    for key in ("assets", "horizons_bars", "splits"):
        if key not in cfg:
            raise ValueError(f"{path}: config lacks required key {key!r}")
    parse_splits(cfg["splits"])
    check_horizons(cfg["horizons_bars"])
    return dict(cfg)


def make_run_dir(results_dir: Path, script: str, seed: int,
                 now: dt.datetime | None = None) -> tuple[str, Path]:
    """Create ``<results>/<script>/<UTC stamp>_seed<seed>[_n]/`` (never reusing a dir); return (run_id, path)."""
    now = now or dt.datetime.now(dt.UTC)
    stem = f"{now:%Y%m%dT%H%M%SZ}_seed{seed}"
    for i in range(MAX_RUN_DIR_SUFFIX):
        name = stem if i == 0 else f"{stem}_{i}"
        path = Path(results_dir) / script / name
        try:
            path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return f"{script}/{name}", path
    raise RuntimeError(f"could not create a fresh run directory under {results_dir / script}")


# --------------------------------------------------------------------------------------- raw files
def find_raw_zips(raw_dir: str | Path, symbol: str, kind: str) -> list[Path]:
    """Sorted ``<raw>/<symbol>/<kind>/*.zip`` (the layout written by scripts/download_binance.py)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return sorted((Path(raw_dir) / symbol / kind).glob("*.zip"))


def read_zips(paths: Sequence[Path]) -> list[pd.DataFrame]:
    """read_kline_zip on every path; short bars are allowed so the known early-closed halt bar loads."""
    return [D.read_kline_zip(p, allow_short_bars=True) for p in paths]


def raw_inventory(paths: Sequence[Path]) -> dict[str, Any]:
    """File count, first/last name and one sha256 over the sorted '<name> <sha256>' lines (provenance)."""
    names = [Path(p).name for p in paths]
    lines = [f"{Path(p).name} {D.sha256_of_file(p)}" for p in paths]
    return {"n_files": len(paths), "first": names[0] if names else None, "last": names[-1] if names else None,
            "sha256_of_listing": sha256_bytes("\n".join(lines).encode())}


# --------------------------------------------------------------------------------------- frame
def _indexed_by_bar_id(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    raw = pd.concat(list(frames), ignore_index=True)
    raw["bar_id"] = raw["open_time"].dt.as_unit("ns").astype("int64") // D.BAR_NS
    return raw.drop_duplicates("bar_id").set_index("bar_id").sort_index()


def monthly_crosscheck(daily: Sequence[pd.DataFrame], monthly: Sequence[pd.DataFrame]) -> dict[str, Any]:
    """Daily-vs-monthly comparison on overlapping bars (docs/data_notes.md section 8, check 4).

    Returns a dict shaped like ``frame.attrs['dedup']`` (n_duplicate_bar_ids, n_rows_dropped,
    n_disagreeing, disagreements) plus n_monthly_files, n_monthly_only_bars and disagreement_dates.
    Disagreement records carry bar_id, open_time, both file names and the first differing column, never
    the values (so nothing price-like reaches meta.json or the data report).
    """
    empty = {"n_monthly_files": len(monthly), "n_duplicate_bar_ids": 0, "n_rows_dropped": 0,
             "n_disagreeing": 0, "n_monthly_only_bars": 0, "disagreement_dates": [], "disagreements": []}
    if not daily or not monthly:
        return empty
    d, m = _indexed_by_bar_id(daily), _indexed_by_bar_id(monthly)
    common = d.index.intersection(m.index)
    a = d.loc[common, D.NUMERIC_COLUMNS]
    b = m.loc[common, D.NUMERIC_COLUMNS]
    differs = ~((a == b) | (a.isna() & b.isna()))
    records = []
    for bar_id in common[differs.any(axis=1).to_numpy()]:
        row = differs.loc[bar_id].to_numpy(dtype=bool)
        records.append({"bar_id": int(bar_id), "open_time": d.at[bar_id, "open_time"].isoformat(),
                        "kept_file": str(d.at[bar_id, "src_file"]), "dropped_file": str(m.at[bar_id, "src_file"]),
                        "column": str(differs.columns[int(np.flatnonzero(row)[0])])})
    return {**empty, "n_duplicate_bar_ids": len(common), "n_rows_dropped": len(common),
            "n_disagreeing": len(records), "n_monthly_only_bars": len(m.index.difference(d.index)),
            "disagreement_dates": sorted({r["open_time"][:10] for r in records}), "disagreements": records}


def build_symbol_frame(daily: Sequence[pd.DataFrame], monthly: Sequence[pd.DataFrame] = ()) -> pd.DataFrame:
    """Canonical bar frame with returns from the DAILY files; ``attrs['dedup']`` = monthly cross-check."""
    if not daily:
        raise ValueError("no daily frames to build from")
    symbol = daily[0].attrs.get("symbol", "")
    frame = D.add_returns(D.build_bar_frame(list(daily)))
    frame.attrs["symbol"] = symbol
    frame.attrs["dedup"] = monthly_crosscheck(daily, monthly)
    return frame


def qa_summary(frame: pd.DataFrame, known_gap_dates: Sequence[str] = KNOWN_GAP_DATES) -> dict[str, Any]:
    """Counts-only view of evf.data.qa_report (no per-bar values) for meta.json."""
    qa = D.qa_report(frame, list(known_gap_dates))
    keys = ("symbol", "n_bars", "n_present", "n_missing", "start", "end", "unit_counts", "duplicate_counts",
            "zero_volume_count", "unknown_gap_days", "known_gap_days_without_gaps", "ok")
    out = {k: qa[k] for k in keys}
    out.update({"n_gaps": len(qa["gaps"]), "n_gap_days": len(qa["gap_days"]),
                "n_span_violations": len(qa["span_violations"]),
                "n_rows_per_day_violations": len(qa["rows_per_day_violations"]),
                "n_monthly_only_bars": int(frame.attrs.get("dedup", {}).get("n_monthly_only_bars", 0)),
                "disagreement_dates": list(frame.attrs.get("dedup", {}).get("disagreement_dates", []))})
    return out


# --------------------------------------------------------------------------------------- rows
def hourly_origins(frame: pd.DataFrame, stride_bars: int) -> pd.Index:
    """Origin bar_ids: last bar of each ``stride_bars`` block (clock hour for 12) that is present."""
    mask = D.origin_mask(frame, stride_bars).to_numpy(dtype=bool) & ~frame["missing"].to_numpy(dtype=bool)
    return pd.Index(frame.index.to_numpy(dtype=np.int64)[mask], name="bar_id")


def dataset_columns(horizons_bars: Sequence[int]) -> list[str]:
    """Column order of the parquet files: keys, features, labels per horizon, split."""
    cols = [*KEY_COLUMNS, *FEATURE_COLUMNS]
    for h in check_horizons(horizons_bars):
        cols.extend(label_names(h))
    cols.append(SPLIT_COLUMN)
    return cols


def assemble_rows(frame: pd.DataFrame, symbol: str, cfg: Mapping[str, Any]) -> pd.DataFrame:
    """One row per present hourly origin: keys, features, labels, ``split`` (None outside every split)
    and ``keep`` (split assigned and, with purge_crossing_targets, longest-horizon window in the same
    split). Unfiltered; callers select ``keep``.
    """
    horizons = check_horizons(cfg["horizons_bars"])
    stride = int(cfg.get("origin_stride_bars", D.BARS_PER_HOUR))
    origins = hourly_origins(frame, stride)
    features = make_features(frame, cfg, origins=origins)
    labels = make_labels(frame, origins, horizons)
    close = frame.loc[origins, "close_time"]
    close.index = origins
    split = assign_split(close, cfg["splits"])
    keep = split.notna()
    if bool(cfg.get("purge_crossing_targets", True)):
        shared, _ = purge_crossing(origins, window_end_close_times(close, horizons), split, cfg["splits"])
        keep = keep & shared.reindex(origins).astype(bool)

    table = pd.DataFrame({"symbol": symbol, "bar_id": origins.to_numpy(dtype=np.int64), "close_time": close},
                         index=origins)
    table = pd.concat([table, features, labels], axis=1)
    if len(table) != len(origins) or not table.index.equals(origins):
        raise RuntimeError("feature/label alignment on origins failed")
    table[SPLIT_COLUMN] = split.to_numpy()
    table[KEEP_COLUMN] = keep.to_numpy(dtype=bool)
    return table


def features_ok_mask(table: pd.DataFrame) -> pd.Series:
    """True where every feature column is finite."""
    vals = table[list(FEATURE_COLUMNS)].to_numpy(dtype="float64")
    return pd.Series(np.isfinite(vals).all(axis=1), index=table.index)


def split_counts(table: pd.DataFrame, horizons_bars: Sequence[int],
                 detailed_splits: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Per split: ``n_rows`` (kept); for ``detailed_splits`` also n_origins (before purge), n_purged,
    n_features_ok, and per horizon n_nonvoid, n_zero_label (non-void rows whose log_y_H is not finite,
    i.e. y_H == 0: a zero-variance window) and n_usable (features ok AND not void AND log_y_H finite).
    Sealed splits must not be in ``detailed_splits`` (row counts only).
    """
    horizons = check_horizons(horizons_bars)
    out: dict[str, dict[str, Any]] = {}
    for name in SPLIT_NAMES:
        in_split = (table[SPLIT_COLUMN] == name).to_numpy(dtype=bool)
        keep = table[KEEP_COLUMN].to_numpy(dtype=bool)
        entry: dict[str, Any] = {"n_rows": int((in_split & keep).sum())}
        if name in detailed_splits:
            sub = table[in_split & keep]
            ok = features_ok_mask(sub).to_numpy(dtype=bool)
            entry.update({"n_origins": int(in_split.sum()), "n_purged": int((in_split & ~keep).sum()),
                          "n_features_ok": int(ok.sum()), "n_nonvoid": {}, "n_zero_label": {}, "n_usable": {}})
            for h in horizons:
                _, void_name, log_name = label_names(h)
                nonvoid = ~sub[void_name].to_numpy(dtype=bool)
                finite_log = np.isfinite(sub[log_name].to_numpy(dtype="float64"))
                entry["n_nonvoid"][str(h)] = int(nonvoid.sum())
                entry["n_zero_label"][str(h)] = int((nonvoid & ~finite_log).sum())
                entry["n_usable"][str(h)] = int((ok & nonvoid & finite_log).sum())
        out[name] = entry
    return out


def aggregate_counts(per_symbol: Mapping[str, Mapping[str, Any]], horizons_bars: Sequence[int]) -> dict[str, Any]:
    """Sum split_counts over symbols; keeps ``per_symbol`` row counts; details only where every symbol has them."""
    horizons = check_horizons(horizons_bars)
    out: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        entries = {s: c[name] for s, c in per_symbol.items()}
        agg: dict[str, Any] = {"n_rows": sum(e["n_rows"] for e in entries.values()),
                               "per_symbol": {s: e["n_rows"] for s, e in entries.items()}}
        if entries and all("n_origins" in e for e in entries.values()):
            for key in ("n_origins", "n_purged", "n_features_ok"):
                agg[key] = sum(e[key] for e in entries.values())
            for key in ("n_nonvoid", "n_zero_label", "n_usable"):
                agg[key] = {str(h): sum(e[key][str(h)] for e in entries.values()) for h in horizons}
        out[name] = agg
    return out


# --------------------------------------------------------------------------------------- bars files
def bars_close_time_bounds(cfg: Mapping[str, Any]) -> dict[str, tuple[pd.Timestamp | None, pd.Timestamp]]:
    """Half-open ``close_time`` bounds ``[lo, hi)`` of each bars file (BARS_FILES keys configured in cfg).

    The first file starts at the raw start (``lo`` None: warm-up bars included); each later file starts
    where the previous file ends; a file ends at its split's range end, except the last of BARS_FILES
    (``val``), which ends at the sealed cutoff (evf.sealed, the first day of the test split) when a sealed
    split is configured. Every bound is capped at the cutoff, so the files partition the pre-cutoff grid
    (train+val+test configs) and no sealed bar is ever covered.
    """
    ranges = parse_splits(cfg["splits"])
    names = [s for s in SPLIT_NAMES if s in BARS_FILES and s in ranges]
    if not names:
        raise ValueError(f"config has none of the bars splits {tuple(BARS_FILES)}")
    cutoff = sealed_cutoff(cfg) if any(s in ranges for s in SEALED_SPLITS) else None
    ends_at_cutoff = list(BARS_FILES)[-1]
    bounds: dict[str, tuple[pd.Timestamp | None, pd.Timestamp]] = {}
    lo: pd.Timestamp | None = None
    for name in names:
        hi = ranges[name][1]
        if cutoff is not None:
            hi = cutoff if name == ends_at_cutoff else min(hi, cutoff)
        bounds[name] = (lo, hi)
        lo = hi
    return bounds


def slice_bars(frame: pd.DataFrame, symbol: str, lo: pd.Timestamp | None, hi: pd.Timestamp) -> pd.DataFrame:
    """BARS_COLUMNS rows of ``frame`` (a canonical bar frame with ``x``) with ``lo <= close_time < hi``."""
    close = frame["close_time"]
    mask = (close < hi).to_numpy(dtype=bool)
    if lo is not None:
        mask = mask & (close >= lo).to_numpy(dtype=bool)
    sub = frame.loc[mask, ["open_time", "close_time", "x", "missing", "src_unit"]]
    keys = pd.DataFrame({"symbol": symbol, "bar_id": sub.index.to_numpy(dtype=np.int64)}, index=sub.index)
    return pd.concat([keys, sub], axis=1).reset_index(drop=True)[list(BARS_COLUMNS)]


# --------------------------------------------------------------------------------------- calendar maxima
def calendar_max_origins(splits_cfg: Mapping[str, Sequence[object]], stride_bars: int) -> dict[str, int]:
    """Largest possible number of origins per symbol and split: 5-minute slots in the range // stride.

    With hourly origins this is 24 x the number of calendar days (2020-22: 26,304; 2023: 8,760;
    2024-25: 17,544), i.e. half of the proposal's pooled maxima 52,608 / 17,520 / 35,088.
    """
    if int(stride_bars) < 1:
        raise ValueError("stride_bars must be >= 1")
    return {name: int(((end - start).value // D.BAR_NS) // int(stride_bars))
            for name, (start, end) in parse_splits(splits_cfg).items()}


def compare_with_maxima(per_symbol_counts: Mapping[str, Mapping[str, Any]],
                        splits_cfg: Mapping[str, Sequence[object]], stride_bars: int) -> dict[str, Any]:
    """Row counts per symbol/split and pooled against the calendar maxima; ``violations`` lists excesses."""
    maxima = calendar_max_origins(splits_cfg, stride_bars)
    n_symbols = len(per_symbol_counts)
    per_symbol_rows = {s: {name: int(c[name]["n_rows"]) for name in maxima} for s, c in per_symbol_counts.items()}
    pooled_rows = {name: sum(r[name] for r in per_symbol_rows.values()) for name in maxima}
    pooled_max = {name: n * n_symbols for name, n in maxima.items()}
    violations = [f"{s}/{name}: {n} rows > calendar max {maxima[name]}"
                  for s, rows in per_symbol_rows.items() for name, n in rows.items() if n > maxima[name]]
    violations += [f"pooled/{name}: {n} rows > pooled max {pooled_max[name]}"
                   for name, n in pooled_rows.items() if n > pooled_max[name]]
    return {"origin_stride_bars": int(stride_bars), "n_symbols": n_symbols, "per_symbol_max": maxima,
            "pooled_max": pooled_max, "per_symbol_rows": per_symbol_rows, "pooled_rows": pooled_rows,
            "violations": violations, "within_maxima": not violations}


# --------------------------------------------------------------------------------------- writing
def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to parquet bytes in memory (so the file can be hashed before it exists)."""
    table = pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return sink.getvalue().to_pybytes()


def write_once(path: Path, data: bytes) -> None:
    """Create ``path`` exclusively (FileExistsError if it exists) and write ``data``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(data)


def json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=False, default=str) + "\n").encode()


def output_paths(out_dir: Path, results_dir: Path) -> dict[str, Path]:
    paths = {name: Path(out_dir) / rel for name, rel in OUTPUT_FILES.items()}
    paths.update({f"bars_{name}": Path(out_dir) / rel for name, rel in BARS_FILES.items()})
    paths["scaler"] = Path(out_dir) / SCALER_FILE
    paths["test_manifest"] = Path(results_dir) / TEST_MANIFEST_NAME
    return paths


def existing_outputs(out_dir: Path, results_dir: Path) -> list[Path]:
    return [p for p in output_paths(out_dir, results_dir).values() if p.exists()]


# --------------------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--raw", default=str(DEFAULT_RAW), help="raw tree: <raw>/<symbol>/{daily,monthly}/*.zip")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="processed dir (train/val/test parquet, scaler)")
    ap.add_argument("--results", default=str(DEFAULT_RESULTS),
                    help="results dir (test_manifest.json, build_dataset/<run_id>/meta.json)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="recorded only; the build is deterministic")
    ap.add_argument("--symbols", nargs="+", default=None, help="default: config 'assets'")
    return ap


def _symbol_line(symbol: str, qa: Mapping[str, Any], dedup: Mapping[str, Any], n_daily: int, n_monthly: int) -> str:
    units = ", ".join(f"{u}={n}" for u, n in qa["unit_counts"].items())
    return (f"[{symbol}] {n_daily} daily + {n_monthly} monthly zips; {qa['n_bars']} bars "
            f"({qa['start']} .. {qa['end']}), {qa['n_missing']} missing in {qa['n_gaps']} gap(s), "
            f"unknown gap days {qa['unknown_gap_days']}, units {units}, zero-volume {qa['zero_volume_count']}, "
            f"span violations {qa['n_span_violations']}; daily-vs-monthly overlap {dedup['n_duplicate_bar_ids']} "
            f"bars, {dedup['n_disagreeing']} disagreeing, {dedup['n_monthly_only_bars']} monthly-only; "
            f"QA ok={qa['ok']}")


def _counts_line(symbol: str, counts: Mapping[str, Mapping[str, Any]]) -> str:
    parts = []
    for name, c in counts.items():
        if "n_origins" in c:
            parts.append(f"{name} {c['n_origins']} origins -> {c['n_rows']} kept (purged {c['n_purged']}, "
                         f"features ok {c['n_features_ok']}, zero-variance labels {c['n_zero_label']}, "
                         f"usable {c['n_usable']})")
        else:
            parts.append(f"{name} {c['n_rows']} rows (sealed: row count only)")
    return f"[{symbol}] " + "; ".join(parts)


def run(args: argparse.Namespace, out: TextIO | None = None) -> int:
    """Execute the build; returns 0 (ok), 1 (error) or 2 (refused: an output already exists)."""
    out = out or sys.stdout
    t0 = time.perf_counter()
    started = utc_now()
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    config_sha = sha256_bytes(cfg_path.read_bytes())
    raw_dir, out_dir, results_dir = Path(args.raw), Path(args.out), Path(args.results)
    symbols = [str(s) for s in (args.symbols or cfg["assets"])]
    horizons = check_horizons(cfg["horizons_bars"])
    stride = int(cfg.get("origin_stride_bars", D.BARS_PER_HOUR))
    purge = bool(cfg.get("purge_crossing_targets", True))
    configured_splits = [s for s in SPLIT_NAMES if s in cfg["splits"]]
    detailed_splits = tuple(s for s in configured_splits if s not in SEALED_SPLITS)
    bars_bounds = bars_close_time_bounds(cfg)
    cutoff = sealed_cutoff(cfg) if any(s in cfg["splits"] for s in SEALED_SPLITS) else None

    existing = existing_outputs(out_dir, results_dir)
    if existing:
        print("refusing to run: outputs already exist (the dataset, including the sealed test set, is "
              "written once; move them aside deliberately or use another --out/--results):", file=out)
        for p in existing:
            print(f"  {p}", file=out)
        return EXIT_REFUSED
    paths = output_paths(out_dir, results_dir)
    sealed_bars_paths = [paths[f"bars_{name}"] for name in bars_bounds if is_sealed_path(paths[f"bars_{name}"])]
    if sealed_bars_paths:
        print("error: a bars file would land on a sealed path (evf.sealed.is_sealed_path); choose another --out: "
              + ", ".join(str(p) for p in sealed_bars_paths), file=out)
        return EXIT_ERROR

    tables: list[pd.DataFrame] = []
    bars_parts: dict[str, list[pd.DataFrame]] = {name: [] for name in bars_bounds}
    per_symbol: dict[str, dict[str, Any]] = {}
    per_symbol_counts: dict[str, dict[str, Any]] = {}
    for symbol in symbols:
        daily_paths = find_raw_zips(raw_dir, symbol, "daily")
        monthly_paths = find_raw_zips(raw_dir, symbol, "monthly")
        if not daily_paths:
            print(f"error: no daily zips under {raw_dir / symbol / 'daily'}", file=out)
            return EXIT_ERROR
        daily, monthly = read_zips(daily_paths), read_zips(monthly_paths)
        frame = build_symbol_frame(daily, monthly)
        qa = qa_summary(frame, KNOWN_GAP_DATES)
        dedup = frame.attrs["dedup"]
        print(_symbol_line(symbol, qa, dedup, len(daily_paths), len(monthly_paths)), file=out)

        table = assemble_rows(frame, symbol, cfg)
        counts = split_counts(table, horizons, detailed_splits)
        print(_counts_line(symbol, counts), file=out)
        per_symbol_counts[symbol] = counts
        per_symbol[symbol] = {
            "raw": {"daily": raw_inventory(daily_paths), "monthly": raw_inventory(monthly_paths)},
            "qa": qa,
            "daily_vs_monthly": {k: v for k, v in dedup.items() if k != "disagreements"},
            "counts": counts,
        }
        tables.append(table[table[KEEP_COLUMN].to_numpy(dtype=bool)].drop(columns=KEEP_COLUMN))
        for name, (lo, hi) in bars_bounds.items():
            bars_parts[name].append(slice_bars(frame, symbol, lo, hi))

    columns = dataset_columns(horizons)
    full = (pd.concat(tables, ignore_index=True).sort_values(["symbol", "bar_id"], kind="stable")
            .reset_index(drop=True))[columns]
    full[SPLIT_COLUMN] = full[SPLIT_COLUMN].astype(str)
    parts = {name: full[full[SPLIT_COLUMN] == name].reset_index(drop=True) for name in configured_splits}
    empty = [name for name, part in parts.items() if len(part) == 0]
    if empty:
        print(f"error: configured split(s) {empty} have no rows (raw data does not cover them?); "
              "nothing written", file=out)
        return EXIT_ERROR
    maxima = compare_with_maxima(per_symbol_counts, cfg["splits"], stride)
    if not maxima["within_maxima"]:
        print("error: row counts exceed the calendar maxima (duplicate origins?): "
              + "; ".join(maxima["violations"]), file=out)
        return EXIT_ERROR
    if TRAIN_SPLIT not in parts:
        print(f"error: config has no {TRAIN_SPLIT!r} split; the scaler needs one", file=out)
        return EXIT_ERROR
    bars = {name: (pd.concat(frames, ignore_index=True).sort_values(["symbol", "bar_id"], kind="stable")
                   .reset_index(drop=True))[list(BARS_COLUMNS)] for name, frames in bars_parts.items()}
    empty_bars = [name for name, df in bars.items() if len(df) == 0]
    if empty_bars:
        print(f"error: bars file(s) {empty_bars} have no bars inside their close_time bounds; nothing written", file=out)
        return EXIT_ERROR
    if cutoff is not None:   # the seal, re-checked on the exact rows about to be written (CLAUDE.md rule 1)
        for name, df in bars.items():
            if not bool((df["close_time"] < cutoff).all()):
                raise RuntimeError(f"bars_{name} contains bars with close_time >= sealed cutoff {cutoff.isoformat()}")

    train = parts[TRAIN_SPLIT]
    scaler = fit_scaler(train[list(FEATURE_COLUMNS)], np.ones(len(train), dtype=bool))
    payloads = {name: to_parquet_bytes(part) for name, part in parts.items()}
    payloads.update({f"bars_{name}": to_parquet_bytes(df) for name, df in bars.items()})
    digests = {name: sha256_bytes(data) for name, data in payloads.items()}

    run_id, run_dir = make_run_dir(results_dir, SCRIPT_NAME, int(args.seed))
    scaler.update({"fitted_on": TRAIN_SPLIT, "symbols": symbols, "run_id": run_id,
                   "config_sha256": config_sha, "train_sha256": digests[TRAIN_SPLIT]})
    write_once(paths["scaler"], json_bytes(scaler))
    outputs: dict[str, Any] = {"scaler": {"path": str(paths["scaler"]), "n_rows": int(scaler["n_rows"])}}
    for name in configured_splits:
        write_once(paths[name], payloads[name])
        outputs[name] = {"path": str(paths[name]), "sha256": digests[name], "n_rows": len(parts[name]),
                         "bytes": len(payloads[name])}
    for name, df in bars.items():
        key = f"bars_{name}"
        lo, hi = bars_bounds[name]
        write_once(paths[key], payloads[key])
        outputs[key] = {"path": str(paths[key]), "sha256": digests[key], "n_rows": len(df),
                        "bytes": len(payloads[key]),
                        "per_symbol": {s: int((df["symbol"] == s).sum()) for s in symbols},
                        "n_missing": int(df["missing"].sum()),
                        "close_time_ge": None if lo is None else lo.isoformat(), "close_time_lt": hi.isoformat()}
    git = git_info()
    if "test" in parts:
        manifest = {"created": utc_now(), "run_id": run_id, "git": git, "path": str(paths["test"]),
                    "sha256": digests["test"], "bytes": len(payloads["test"]), "n_rows": len(parts["test"]),
                    "n_rows_per_symbol": {s: r["test"] for s, r in maxima["per_symbol_rows"].items()},
                    "columns": columns, "config_sha256": config_sha,
                    "note": "sealed: only scripts/final_eval.py may read this file (CLAUDE.md rule 1)"}
        write_once(paths["test_manifest"], json_bytes(manifest))
        outputs["test_manifest"] = str(paths["test_manifest"])

    wall = time.perf_counter() - t0
    meta = {
        "script": "scripts/build_dataset.py", "run_id": run_id, "started": started, "finished": utc_now(),
        "wall_time_s": round(wall, 3), "git": git, "seed": int(args.seed), "stochastic": False,
        "argv": list(sys.argv), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "config_path": str(cfg_path), "config_sha256": config_sha, "config": cfg,
        "environment": environment_info(), "known_gap_dates": list(KNOWN_GAP_DATES),
        "symbols": symbols, "horizons_bars": horizons, "origin_stride_bars": stride,
        "purge_crossing_targets": purge, "columns": columns, "feature_columns": list(FEATURE_COLUMNS),
        "bars_columns": list(BARS_COLUMNS),
        "sealed_cutoff": None if cutoff is None else cutoff.isoformat(),
        "per_symbol": per_symbol, "counts": aggregate_counts(per_symbol_counts, horizons),
        "calendar_maxima": maxima, "outputs": outputs,
    }
    write_once(run_dir / "meta.json", json_bytes(meta))
    written = ", ".join(f"{name} {outputs[name]['n_rows']} rows" for name in configured_splits)
    print(f"wrote {written} under {out_dir}; scaler on {scaler['n_rows']} train rows; "
          f"meta {run_dir / 'meta.json'}; {wall:.1f}s", file=out)
    bars_written = ", ".join(f"bars_{name} {len(df)} bars [{outputs[f'bars_{name}']['close_time_ge'] or 'raw start'} "
                             f".. {outputs[f'bars_{name}']['close_time_lt']})" for name, df in bars.items())
    print(f"wrote {bars_written}; every bar closes before the sealed cutoff "
          f"{'(none configured)' if cutoff is None else cutoff.isoformat()}", file=out)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
