#!/usr/bin/env python
"""Write a small synthetic Binance-style raw kline tree for tests (no network, seeded).

Layout written under ``--out`` (mirrors scripts/download_binance.py: <out>/<symbol>/<kind>/<file>)::

    BTCUSDT/daily/BTCUSDT-5m-2024-12-30.zip      ms units, complete (288 rows)
    BTCUSDT/daily/BTCUSDT-5m-2024-12-31.zip      ms units, 2-hour gap 02:00-04:00 UTC (264 rows)
    BTCUSDT/daily/BTCUSDT-5m-2025-01-01.zip      us units, with a header row
    BTCUSDT/daily/BTCUSDT-5m-2025-01-02.zip      us units, complete
    BTCUSDT/monthly/BTCUSDT-5m-2024-12.zip       ms units, 2024-12-29 .. 2024-12-31 (same gap), one row
                                                 (2024-12-30 13:15) DISAGREES with the daily file
    + a .CHECKSUM beside every zip: '<64 hex>  <filename>' (sha256sum format, no trailing newline)
    + synthetic_manifest.json describing what was written (gap, header file, disagreement, sha256s)

Prices follow a seeded log random walk (numpy.random.default_rng(seed)) that runs continuously over
2024-12-29 .. 2025-01-02, so the daily and monthly files agree except for the planted row.
The CSV layout follows docs/data_notes.md section 3 (12 columns, no header, 8-decimal strings).

Usage:
    .venv/bin/python tests/fixtures/make_synthetic_klines.py --out /tmp/evf_synth [--seed 0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

BAR_MS = 5 * 60 * 1_000
BARS_PER_DAY = 288
UNIT_SCALE = {"ms": 1, "us": 1_000}                       # multiplier from ms to the file's unit
SPAN = {"ms": BAR_MS - 1, "us": BAR_MS * 1_000 - 1}        # close_time - open_time in the file's unit
CSV_HEADER = ("open_time,open,high,low,close,volume,close_time,quote_asset_volume,number_of_trades,"
              "taker_buy_base_volume,taker_buy_quote_volume,ignore")
ZIP_DATE_TIME = (2020, 1, 1, 0, 0, 0)                     # fixed member timestamp -> deterministic zips

SYNTH_CONFIG: dict[str, Any] = {
    "symbol": "BTCUSDT",
    "interval": "5m",
    "p0": 95_000.0,                 # starting price (USDT)
    "substeps": 4,                  # sub-steps per bar used to form high/low
    "sigma_substep": 4e-4,          # log-return std per sub-step (~8e-4 per 5-min bar)
    "volume_log_mean": 3.0,         # log of ~20 BTC per bar
    "volume_log_sd": 0.5,
    "trades_mean": 3000.0,
    "taker_frac_range": (0.35, 0.65),
    "path_days": ["2024-12-29", "2024-12-30", "2024-12-31", "2025-01-01", "2025-01-02"],
    "daily": {"2024-12-30": "ms", "2024-12-31": "ms", "2025-01-01": "us", "2025-01-02": "us"},
    "monthly": {"2024-12": {"days": ["2024-12-29", "2024-12-30", "2024-12-31"], "unit": "ms"}},
    "gap": {"date": "2024-12-31", "start_hour": 2, "n_bars": 24},      # 02:00-04:00 UTC removed
    "header_file_date": "2025-01-01",
    "disagreement": {"date": "2024-12-30", "time": "13:15", "close_rel": 4e-4, "trades_delta": 1378},
}


# --------------------------------------------------------------------------------------- rows
def epoch_ms(date: str) -> int:
    return int(pd.Timestamp(date, tz="UTC").value // 1_000_000)


def make_price_path(rng: np.random.Generator, n_bars: int, cfg: dict[str, Any]
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Seeded log random walk with sub-steps; returns open, high, low, close arrays of length n_bars."""
    k = cfg["substeps"]
    inc = rng.normal(0.0, cfg["sigma_substep"], size=(n_bars, k))
    logp = np.log(cfg["p0"]) + np.cumsum(inc.ravel()).reshape(n_bars, k)
    close = np.exp(logp[:, -1])
    open_ = np.concatenate(([cfg["p0"]], close[:-1]))
    path = np.exp(logp)
    high = np.maximum(open_, path.max(axis=1))
    low = np.minimum(open_, path.min(axis=1))
    return open_, high, low, close


def make_rows(rng: np.random.Generator, first_date: str, n_bars: int, cfg: dict[str, Any]) -> pd.DataFrame:
    """Kline rows (ms timestamps, float prices/volumes, int trades) for n_bars from first_date 00:00 UTC."""
    open_, high, low, close = make_price_path(rng, n_bars, cfg)
    volume = rng.lognormal(cfg["volume_log_mean"], cfg["volume_log_sd"], size=n_bars)
    n_trades = rng.poisson(cfg["trades_mean"], size=n_bars)
    taker_frac = rng.uniform(*cfg["taker_frac_range"], size=n_bars)
    mid = (open_ + close) / 2
    open_ms = epoch_ms(first_date) + BAR_MS * np.arange(n_bars, dtype=np.int64)
    return pd.DataFrame({
        "open_time": open_ms, "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "close_time": open_ms + BAR_MS - 1, "quote_asset_volume": volume * mid,
        "number_of_trades": n_trades, "taker_buy_base_volume": volume * taker_frac,
        "taker_buy_quote_volume": volume * taker_frac * mid, "ignore": np.zeros(n_bars),
    })


def rows_for_day(path_rows: pd.DataFrame, date: str) -> pd.DataFrame:
    start = epoch_ms(date)
    sel = (path_rows["open_time"] >= start) & (path_rows["open_time"] < start + BAR_MS * BARS_PER_DAY)
    return path_rows[sel].reset_index(drop=True)


def drop_gap(rows: pd.DataFrame, start_hour: int, n_bars: int) -> pd.DataFrame:
    """Remove n_bars rows starting at start_hour:00 of the rows' first day (an exchange-halt gap)."""
    day_start = int(rows["open_time"].iloc[0]) // (BAR_MS * BARS_PER_DAY) * (BAR_MS * BARS_PER_DAY)
    gap_start = day_start + start_hour * 12 * BAR_MS
    gap_end = gap_start + n_bars * BAR_MS
    keep = (rows["open_time"] < gap_start) | (rows["open_time"] >= gap_end)
    return rows[keep].reset_index(drop=True)


# --------------------------------------------------------------------------------------- writing
def format_csv(rows: pd.DataFrame, unit: str, header: bool = False) -> bytes:
    """Serialize rows in Binance style: 8-decimal strings, integer timestamps in ``unit``, '0' ignore."""
    scale = UNIT_SCALE[unit]
    lines = [CSV_HEADER] if header else []
    for r in rows.itertuples(index=False):
        ot = int(r.open_time) * scale
        ct = int(r.close_time) * scale if r.close_time != r.open_time + BAR_MS - 1 else ot + SPAN[unit]
        lines.append(f"{ot},{r.open:.8f},{r.high:.8f},{r.low:.8f},{r.close:.8f},{r.volume:.8f},{ct},"
                     f"{r.quote_asset_volume:.8f},{int(r.number_of_trades)},{r.taker_buy_base_volume:.8f},"
                     f"{r.taker_buy_quote_volume:.8f},{int(r.ignore)}")
    return ("\n".join(lines) + "\n").encode()


def write_kline_zip(path: Path, rows: pd.DataFrame, unit: str, header: bool = False,
                    csv_bytes: bytes | None = None) -> str:
    """Write one zip with a single CSV member named after the zip; returns the zip's sha256 hex.

    ``csv_bytes`` overrides the serialization (tests use it to plant malformed content).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = csv_bytes if csv_bytes is not None else format_csv(rows, unit, header=header)
    info = zipfile.ZipInfo(path.stem + ".csv", date_time=ZIP_DATE_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(info, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_checksum(zip_path: Path, digest: str | None = None) -> Path:
    """Write '<sha256>  <filename>' with no trailing newline beside the zip; returns the CHECKSUM path."""
    zip_path = Path(zip_path)
    digest = digest or hashlib.sha256(zip_path.read_bytes()).hexdigest()
    out = zip_path.with_name(zip_path.name + ".CHECKSUM")
    out.write_bytes(f"{digest}  {zip_path.name}".encode())
    return out


# --------------------------------------------------------------------------------------- tree
def make_synthetic_tree(out: str | Path, seed: int = 0, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the synthetic raw tree described in the module docstring; return a manifest dict."""
    cfg = cfg or SYNTH_CONFIG
    out = Path(out)
    rng = np.random.default_rng(seed)
    symbol, interval = cfg["symbol"], cfg["interval"]
    days = cfg["path_days"]
    path_rows = make_rows(rng, days[0], BARS_PER_DAY * len(days), cfg)
    gap = cfg["gap"]

    def day_rows(date: str) -> pd.DataFrame:
        rows = rows_for_day(path_rows, date)
        if date == gap["date"]:
            rows = drop_gap(rows, gap["start_hour"], gap["n_bars"])
        return rows

    manifest: dict[str, Any] = {"seed": seed, "symbol": symbol, "interval": interval, "out": str(out),
                                "files": {}, "daily": [], "monthly": [], "checksums": []}
    for date, unit in cfg["daily"].items():
        zpath = out / symbol / "daily" / f"{symbol}-{interval}-{date}.zip"
        header = date == cfg["header_file_date"]
        digest = write_kline_zip(zpath, day_rows(date), unit, header=header)
        cpath = write_checksum(zpath, digest)
        manifest["daily"].append(str(zpath))
        manifest["checksums"].append(str(cpath))
        manifest["files"][str(zpath)] = {"kind": "daily", "unit": unit, "header": header, "sha256": digest,
                                         "n_rows": len(day_rows(date))}

    dis = cfg["disagreement"]
    dis_open_ms = epoch_ms(f"{dis['date']} {dis['time']}")
    for month, spec in cfg["monthly"].items():
        rows = pd.concat([day_rows(d) for d in spec["days"]], ignore_index=True)
        i = int(np.flatnonzero(rows["open_time"].to_numpy() == dis_open_ms)[0])
        daily_close = float(rows.at[i, "close"])
        rows.at[i, "close"] = daily_close * (1 + dis["close_rel"])
        rows.at[i, "high"] = max(float(rows.at[i, "high"]), float(rows.at[i, "close"]))
        rows.at[i, "number_of_trades"] = int(rows.at[i, "number_of_trades"]) + dis["trades_delta"]
        zpath = out / symbol / "monthly" / f"{symbol}-{interval}-{month}.zip"
        digest = write_kline_zip(zpath, rows, spec["unit"])
        cpath = write_checksum(zpath, digest)
        manifest["monthly"].append(str(zpath))
        manifest["checksums"].append(str(cpath))
        manifest["files"][str(zpath)] = {"kind": "monthly", "unit": spec["unit"], "header": False,
                                         "sha256": digest, "n_rows": len(rows), "days": spec["days"]}
        manifest["disagreement"] = {
            "file": str(zpath), "open_time": pd.Timestamp(dis_open_ms, unit="ms", tz="UTC").isoformat(),
            "open_time_ms": dis_open_ms, "daily_close": daily_close, "monthly_close": float(rows.at[i, "close"]),
        }

    gap_start_ms = epoch_ms(gap["date"]) + gap["start_hour"] * 12 * BAR_MS
    manifest["gap"] = {
        "file": str(out / symbol / "daily" / f"{symbol}-{interval}-{gap['date']}.zip"),
        "date": gap["date"], "n_missing": gap["n_bars"],
        "start": pd.Timestamp(gap_start_ms, unit="ms", tz="UTC").isoformat(),
        "end_exclusive": pd.Timestamp(gap_start_ms + gap["n_bars"] * BAR_MS, unit="ms", tz="UTC").isoformat(),
    }
    manifest["header_file"] = str(out / symbol / "daily" / f"{symbol}-{interval}-{cfg['header_file_date']}.zip")
    manifest["path_days"] = list(days)
    (out / "synthetic_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory to write the synthetic tree into")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    raw_dir = (ROOT / "data" / "raw").resolve()
    if out == raw_dir or raw_dir in out.parents:
        sys.exit(f"refusing to write synthetic files under the real raw data directory {raw_dir}")
    manifest = make_synthetic_tree(out, seed=args.seed)
    for p, info in manifest["files"].items():
        print(f"{info['sha256']}  {p}  ({info['kind']}, {info['unit']}, {info['n_rows']} rows"
              f"{', header' if info['header'] else ''})")
    print(f"gap: {manifest['gap']['start']} .. {manifest['gap']['end_exclusive']} "
          f"({manifest['gap']['n_missing']} bars) in {Path(manifest['gap']['file']).name}")
    print(f"disagreement: {manifest['disagreement']['open_time']} daily close "
          f"{manifest['disagreement']['daily_close']:.2f} vs monthly {manifest['disagreement']['monthly_close']:.2f}")
    print(f"manifest: {out / 'synthetic_manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
