#!/usr/bin/env python
"""Data report from the RAW Binance kline zips (Phase 1, task 1.3) -> docs/data_report.md.

Reads <raw>/<symbol>/{daily,monthly}/*.zip with the loaders of scripts/build_dataset.py (the series is
built from the DAILY files; monthly files only feed the daily-vs-monthly cross-check) and writes, per
symbol, the evf.data.qa_report output: gaps (missing runs) with the cross-check against the known
exchange-halt dates of docs/data_notes.md section 6, timestamp units, duplicates / disagreements,
zero-volume bars, close-open span violations, rows-per-day violations, and missing bars per month.
Then the usable-count table (calendar maximum, origins, purged, rows, feature-complete, non-void and
usable per horizon) and the label distribution for TRAIN and VAL only.

Sealed test set: nothing under data/processed is read, and before any feature or label is computed the
bar frame is truncated at the first day of the sealed split, so no test-period feature, label or
statistic exists in memory, let alone in the report. The raw-file QA (gaps, units, duplicates) does
cover the full raw range, as the task requires; it contains no price or return statistics.

Outputs: the markdown report (--report, default docs/data_report.md, regenerated each run) and an
immutable copy plus qa_<symbol>.json, missing_per_month.parquet, usable_counts.parquet,
label_summary.parquet and meta.json under <results>/data_report/<run_id>/.

Usage:
    .venv/bin/python scripts/data_report.py --config configs/base.yaml --raw data/raw \
        --report docs/data_report.md --results results [--symbols BTCUSDT ETHUSDT]
"""
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (ROOT / "src", SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# sibling script: raw loaders, row assembly, counts and provenance helpers (single source of truth)
import build_dataset as BD

from evf import data as D
from evf.labels import check_horizons, label_names
from evf.splits import SPLIT_NAMES, parse_splits

SCRIPT_NAME = "data_report"
DEFAULT_REPORT = ROOT / "docs" / "data_report.md"
#: The only splits whose counts and label statistics are reported (everything else is sealed).
REPORT_SPLITS: tuple[str, ...] = tuple(s for s in SPLIT_NAMES if s not in BD.SEALED_SPLITS)
LABEL_QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
MAX_TABLE_ROWS = 200          # long per-bar lists are cut in the markdown (the JSON keeps everything)
POOLED_LABEL = "all"


# --------------------------------------------------------------------------------------- frame helpers
def sealed_cutoff(splits_cfg: Mapping[str, Sequence[object]]) -> pd.Timestamp | None:
    """UTC midnight starting the earliest sealed split in the config, or None if none is configured."""
    ranges = parse_splits(splits_cfg)
    starts = [ranges[s][0] for s in BD.SEALED_SPLITS if s in ranges]
    return min(starts) if starts else None


def truncate_before(frame: pd.DataFrame, cutoff: pd.Timestamp | None) -> pd.DataFrame:
    """Rows with open_time < cutoff (a prefix of the grid, so still contiguous); attrs preserved."""
    if cutoff is None:
        return frame
    out = frame[frame["open_time"] < cutoff]
    out.attrs = dict(frame.attrs)
    return out


def missing_per_month(frame: pd.DataFrame) -> pd.DataFrame:
    """Per UTC month: grid slots, present bars, missing bars, zero-volume bars."""
    present = ~frame["missing"].to_numpy(dtype=bool)
    volume = frame["volume"].to_numpy(dtype="float64")
    per = pd.DataFrame({
        "month": frame["open_time"].dt.strftime("%Y-%m").to_numpy(),
        "slots": 1, "present": present.astype(int), "missing": (~present).astype(int),
        "zero_volume": (present & (volume == 0)).astype(int),
    })
    return per.groupby("month", as_index=False).sum().sort_values("month").reset_index(drop=True)


def known_gap_crosscheck(qa: Mapping[str, Any], known_gap_dates: Sequence[str]) -> list[dict[str, Any]]:
    """One row per known halt date: whether it lies in the loaded range and how many bars are missing."""
    first, last = qa["start"][:10], qa["end"][:10]
    rows = []
    for date in known_gap_dates:
        in_range = first <= date <= last
        n_missing = int(qa["gap_days"].get(date, {}).get("n_missing", 0)) if in_range else 0
        status = "outside range" if not in_range else ("gap found" if n_missing else "NO GAP FOUND")
        rows.append({"date": date, "in_range": in_range, "n_missing": n_missing, "status": status})
    return rows


# --------------------------------------------------------------------------------------- tables
def usable_table(per_symbol_counts: Mapping[str, Mapping[str, Any]], splits_cfg: Mapping[str, Sequence[object]],
                 stride_bars: int, horizons_bars: Sequence[int]) -> pd.DataFrame:
    """Usable counts per symbol and reported split, plus pooled rows (label 'all') against the maxima."""
    horizons = check_horizons(horizons_bars)
    maxima = BD.calendar_max_origins(splits_cfg, stride_bars)
    n_symbols = max(len(per_symbol_counts), 1)
    rows: list[dict[str, Any]] = []
    for symbol, counts in per_symbol_counts.items():
        for split in REPORT_SPLITS:
            if split not in maxima or split not in counts:
                continue
            c = counts[split]
            row = {"symbol": symbol, "split": split, "calendar_max": maxima[split], "origins": c["n_origins"],
                   "purged": c["n_purged"], "rows": c["n_rows"], "features_ok": c["n_features_ok"]}
            for h in horizons:
                row[f"nonvoid_{h}"] = c["n_nonvoid"][str(h)]
                row[f"usable_{h}"] = c["n_usable"][str(h)]
            rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    pooled = table.drop(columns="symbol").groupby("split", as_index=False, sort=False).sum()
    pooled["symbol"] = POOLED_LABEL
    pooled["calendar_max"] = pooled["split"].map(lambda s: maxima[s] * n_symbols)
    return pd.concat([table, pooled[table.columns]], ignore_index=True)


def label_summary(table: pd.DataFrame, horizons_bars: Sequence[int]) -> pd.DataFrame:
    """Per (symbol, split, H) over kept rows of the reported splits: n, void count/fraction, zero labels,
    and quantiles of log_y_H over finite values. Never sees a sealed split (the input is pre-filtered).
    """
    horizons = check_horizons(horizons_bars)
    kept = table[table[BD.KEEP_COLUMN].to_numpy(dtype=bool) & table[BD.SPLIT_COLUMN].isin(REPORT_SPLITS).to_numpy()]
    rows: list[dict[str, Any]] = []
    for (symbol, split), sub in kept.groupby(["symbol", BD.SPLIT_COLUMN], sort=False):
        for h in horizons:
            y_name, void_name, log_name = label_names(h)
            void = sub[void_name].to_numpy(dtype=bool)
            y = sub[y_name].to_numpy(dtype="float64")[~void]
            log_y = sub[log_name].to_numpy(dtype="float64")[~void]
            finite = log_y[np.isfinite(log_y)]
            row: dict[str, Any] = {"symbol": symbol, "split": split, "horizon_bars": h, "n_rows": len(sub),
                                   "n_void": int(void.sum()), "void_frac": float(void.mean()) if len(sub) else np.nan,
                                   "n_zero": int(np.sum(y == 0)), "mean_log_y": float(finite.mean()) if len(finite) else np.nan}
            for q in LABEL_QUANTILES:
                row[f"q{round(q * 100):02d}_log_y"] = float(np.quantile(finite, q)) if len(finite) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------- markdown
def _fmt(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return "nan" if np.isnan(value) else f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], max_rows: int = MAX_TABLE_ROWS) -> str:
    """A GitHub-flavoured markdown table; rows beyond ``max_rows`` are replaced by a count line."""
    if not rows:
        return "_none_"
    lines = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in rows[:max_rows]]
    if len(rows) > max_rows:
        lines.append(f"\n_{len(rows) - max_rows} more rows omitted (see the JSON under results/)._")
    return "\n".join(lines)


def df_table(df: pd.DataFrame, columns: Sequence[str] | None = None) -> str:
    cols = list(columns) if columns is not None else list(df.columns)
    return md_table(cols, df[cols].to_numpy().tolist()) if len(df) else "_none_"


def render_symbol_section(symbol: str, qa: Mapping[str, Any], dedup: Mapping[str, Any],
                          per_month: pd.DataFrame, n_daily: int, n_monthly: int,
                          known_gap_dates: Sequence[str]) -> str:
    units = ", ".join(f"{u}: {n}" for u, n in qa["unit_counts"].items())
    overview = md_table(["item", "value"], [
        ["daily zips / monthly zips", f"{n_daily} / {n_monthly}"],
        ["grid", f"{qa['start']} .. {qa['end']} ({qa['n_bars']} slots)"],
        ["present / missing bars", f"{qa['n_present']} / {qa['n_missing']}"],
        ["timestamp units (present rows)", units],
        ["zero-volume bars", qa["zero_volume_count"]],
        ["daily-vs-monthly overlap bars", dedup["n_duplicate_bar_ids"]],
        ["daily-vs-monthly disagreeing bars", f"{dedup['n_disagreeing']} (dates: {_fmt(dedup['disagreement_dates']) or '-'})"],
        ["bars only in monthly files", dedup["n_monthly_only_bars"]],
        ["close-open span violations", len(qa["span_violations"])],
        ["days with != 288 present bars", len(qa["rows_per_day_violations"])],
        ["unknown gap days", _fmt(qa["unknown_gap_days"]) or "-"],
        ["known halt dates in range without a gap", _fmt(qa["known_gap_days_without_gaps"]) or "-"],
        ["QA ok (no unknown gap days, no span violations, no unexplained day counts)", qa["ok"]],
    ])
    gaps = md_table(["start (open_time)", "end (open_time)", "bars", "dates", "known halt"],
                    [[g["start"], g["end"], g["n_bars"], g["dates"], g["known"]] for g in qa["gaps"]])
    cross = md_table(["date", "in range", "missing bars", "status"],
                     [[r["date"], r["in_range"], r["n_missing"], r["status"]]
                      for r in known_gap_crosscheck(qa, known_gap_dates)])
    days = md_table(["date", "present bars", "grid slots", "edge day", "known halt date"],
                    [[v["date"], v["n_present"], v["grid_slots"], v["edge"], v["in_known_gap_dates"]]
                     for v in qa["rows_per_day_violations"]])
    spans = md_table(["open_time", "close_time", "span (ns)", "expected (ns)", "file"],
                     [[v["open_time"], v["close_time"], v["span_ns"], v["expected_ns"], v["src_file"]]
                      for v in qa["span_violations"]])
    months = df_table(per_month, ["month", "slots", "present", "missing", "zero_volume"])
    return "\n\n".join([
        f"## {symbol}", "### Overview", overview,
        "### Gaps (runs of missing bars)", gaps,
        "### Known exchange halts (docs/data_notes.md section 6) cross-check", cross,
        "### Days with a bar count other than 288", days,
        "### Close-open span violations (early-closed bars)", spans,
        "### Bars per month", months,
    ])


def render_report(header: Mapping[str, Any], sections: Sequence[str], usable: pd.DataFrame,
                  labels: pd.DataFrame, horizons_bars: Sequence[int]) -> str:
    git = header["git"]
    dirty = " (dirty)" if git.get("dirty") else ""
    provenance = (
        f"Generated {header['generated']} by `scripts/data_report.py` (run `{header['run_id']}`, git "
        f"`{git['sha']}`{dirty}); config `{header['config_path']}` (sha256 `{header['config_sha256'][:12]}`); "
        f"raw dir `{header['raw_dir']}`; symbols {', '.join(header['symbols'])}; horizons "
        f"{list(horizons_bars)} bars; origin stride {header['origin_stride_bars']} bars."
    )
    scope = (
        "Scope: the raw-file QA below covers the full range of the downloaded files (data availability only: "
        "no price or return statistics). Usable counts and label distributions are reported for "
        f"{' and '.join(REPORT_SPLITS)} only; the bar frame is truncated before the first sealed day before any "
        "feature or label is computed (CLAUDE.md rule 1)."
    )
    intro = f"# Data report: Binance SPOT 5-minute klines\n\n{provenance}\n\n{scope}"
    usable_md = df_table(usable) if len(usable) else "_none_"
    labels_md = df_table(labels) if len(labels) else "_none_"
    maxima_note = (
        "Calendar maximum = 5-minute slots in the split's date range // origin stride; the pooled rows "
        f"(`{POOLED_LABEL}`) use the maximum times the number of symbols (the proposal's 52,608 / 17,520 / "
        "35,088 for two symbols with the base config). `features_ok` = every feature finite (warm-up rows "
        "excluded); `usable_H` = features ok, the H-bar label not void, and log_y_H finite (zero-variance windows counted in n_zero_label)."
    )
    reported = " and ".join(REPORT_SPLITS)
    usable_heading = f"## Usable counts ({reported} only)"
    labels_heading = (f"## Label distribution ({reported} only; log of cumulative realized variance over "
                      "non-void rows)")
    return "\n\n".join([intro, *sections, usable_heading, maxima_note, usable_md, labels_heading, labels_md]) + "\n"


# --------------------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(BD.DEFAULT_CONFIG))
    ap.add_argument("--raw", default=str(BD.DEFAULT_RAW), help="raw tree: <raw>/<symbol>/{daily,monthly}/*.zip")
    ap.add_argument("--report", default=str(DEFAULT_REPORT), help="markdown report path (regenerated)")
    ap.add_argument("--results", default=str(BD.DEFAULT_RESULTS), help="results dir (data_report/<run_id>/)")
    ap.add_argument("--seed", type=int, default=BD.DEFAULT_SEED, help="recorded only; the report is deterministic")
    ap.add_argument("--symbols", nargs="+", default=None, help="default: config 'assets'")
    return ap


def run(args: argparse.Namespace, out: TextIO | None = None) -> int:
    """Build the report; returns 0 (ok) or 1 (error)."""
    out = out or sys.stdout
    t0 = time.perf_counter()
    started = BD.utc_now()
    cfg_path = Path(args.config)
    cfg = BD.load_config(cfg_path)
    config_sha = BD.sha256_bytes(cfg_path.read_bytes())
    raw_dir, results_dir, report_path = Path(args.raw), Path(args.results), Path(args.report)
    symbols = [str(s) for s in (args.symbols or cfg["assets"])]
    horizons = check_horizons(cfg["horizons_bars"])
    stride = int(cfg.get("origin_stride_bars", D.BARS_PER_HOUR))
    cutoff = sealed_cutoff(cfg["splits"])

    sections: list[str] = []
    qa_full: dict[str, dict[str, Any]] = {}
    per_symbol_counts: dict[str, dict[str, Any]] = {}
    per_symbol_meta: dict[str, dict[str, Any]] = {}
    months: list[pd.DataFrame] = []
    tables: list[pd.DataFrame] = []
    for symbol in symbols:
        daily_paths = BD.find_raw_zips(raw_dir, symbol, "daily")
        monthly_paths = BD.find_raw_zips(raw_dir, symbol, "monthly")
        if not daily_paths:
            print(f"error: no daily zips under {raw_dir / symbol / 'daily'}", file=out)
            return BD.EXIT_ERROR
        frame = BD.build_symbol_frame(BD.read_zips(daily_paths), BD.read_zips(monthly_paths))
        dedup = frame.attrs["dedup"]
        qa = D.qa_report(frame, list(BD.KNOWN_GAP_DATES))
        qa_full[symbol] = {**qa, "daily_vs_monthly": dedup}
        per_month = missing_per_month(frame)
        months.append(per_month.assign(symbol=symbol))
        print(BD._symbol_line(symbol, BD.qa_summary(frame, BD.KNOWN_GAP_DATES), dedup,
                              len(daily_paths), len(monthly_paths)), file=out)
        sections.append(render_symbol_section(symbol, qa, dedup, per_month, len(daily_paths),
                                              len(monthly_paths), BD.KNOWN_GAP_DATES))

        trunc = truncate_before(frame, cutoff)
        if len(trunc):
            table = BD.assemble_rows(trunc, symbol, cfg)
            counts = BD.split_counts(table, horizons, REPORT_SPLITS)
            per_symbol_counts[symbol] = {s: counts[s] for s in REPORT_SPLITS}
            print(BD._counts_line(symbol, per_symbol_counts[symbol]), file=out)
            tables.append(table)
        per_symbol_meta[symbol] = {
            "raw": {"daily": BD.raw_inventory(daily_paths), "monthly": BD.raw_inventory(monthly_paths)},
            "qa": BD.qa_summary(frame, BD.KNOWN_GAP_DATES),
            "n_bars_before_cutoff": len(trunc),
        }

    usable = usable_table(per_symbol_counts, cfg["splits"], stride, horizons)
    labels = label_summary(pd.concat(tables, ignore_index=True), horizons) if tables else pd.DataFrame()
    run_id, run_dir = BD.make_run_dir(results_dir, SCRIPT_NAME, int(args.seed))
    git = BD.git_info()
    header = {"generated": BD.utc_now(), "run_id": run_id, "git": git, "config_path": str(cfg_path),
              "config_sha256": config_sha, "raw_dir": str(raw_dir), "symbols": symbols,
              "origin_stride_bars": stride}
    text = render_report(header, sections, usable, labels, horizons)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text)
    BD.write_once(run_dir / report_path.name, text.encode())
    for symbol, qa in qa_full.items():
        BD.write_once(run_dir / f"qa_{symbol}.json", BD.json_bytes(qa))
    if months:
        BD.write_once(run_dir / "missing_per_month.parquet", BD.to_parquet_bytes(pd.concat(months, ignore_index=True)))
    if len(usable):
        BD.write_once(run_dir / "usable_counts.parquet", BD.to_parquet_bytes(usable))
    if len(labels):
        BD.write_once(run_dir / "label_summary.parquet", BD.to_parquet_bytes(labels))
    wall = time.perf_counter() - t0
    meta = {
        "script": "scripts/data_report.py", "run_id": run_id, "started": started, "finished": BD.utc_now(),
        "wall_time_s": round(wall, 3), "git": git, "seed": int(args.seed), "stochastic": False,
        "argv": list(sys.argv), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "config_path": str(cfg_path), "config_sha256": config_sha, "config": cfg,
        "environment": BD.environment_info(), "known_gap_dates": list(BD.KNOWN_GAP_DATES),
        "sealed_cutoff": cutoff.isoformat() if cutoff is not None else None, "reported_splits": list(REPORT_SPLITS),
        "symbols": symbols, "report_path": str(report_path), "per_symbol": per_symbol_meta,
        "usable_counts": usable.to_dict("records"),
    }
    BD.write_once(run_dir / "meta.json", BD.json_bytes(meta))
    print(f"wrote {report_path} (copy + JSON/parquet under {run_dir}); {wall:.1f}s", file=out)
    return BD.EXIT_OK


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
