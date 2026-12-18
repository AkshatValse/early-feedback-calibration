"""Leakage / test-set-contamination audit of the Phase 1 data pipeline (leakage-auditor run, 2026-10-21).

Scope: src/evf/{data,features,labels,splits}.py, scripts/build_dataset.py, scripts/data_report.py. Each test
pins one claim of the audit brief with a construction sharper than the existing suite:

  A. the rolling semantics trailing_sum relies on (pandas fixed window, closed='right') are trailing-inclusive;
  B. perturbing ONLY bar k+1 (values, or its missing flag) leaves every feature at origin k unchanged;
  C. the calibrator-facing x series is NaN at a missing bar and at the bar after it, nothing is filled or
     bridged, and the reference calibrator voids on that NaN (a zero-fill would silently cover instead);
  D. labels for every configured horizon equal forward sums recomputed independently from the raw zips;
  E. end-to-end contamination: changing prices/volumes and planting a gap in the TEST-period raw files leaves
     train.parquet, val.parquet and scaler.json byte-identical (while the sealed file does change);
  F. the real configs/base.yaml boundaries (train/val and val/test), in ms and us close_time units: no kept
     lower-split row's window reaches the boundary, and the origin that closes at 23:59:59.999 on the last
     day (issued at 00:00 of the next split) is dropped for every horizon;
  G. data_report.py never hands a frame containing test-period bars to the feature/label code, and never
     asks for detailed counts of the sealed split;
  H. static guard: no Phase 1 module/script contains a parquet reader, a centred/backward window or a fill.

Synthetic data only (tests/fixtures/make_synthetic_klines.py); nothing under data/ or results/ is touched.
"""
from __future__ import annotations

import copy
import importlib.util
import io
import json
import math
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from evf import data as D
from evf.calibration import EarlyFeedbackCalibrator
from evf.features import make_features, trailing_sum
from evf.labels import BAR_DURATION, label_names

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod            # data_report does `import build_dataset`
    spec.loader.exec_module(mod)
    return mod


SYN = _load("make_synthetic_klines", ROOT / "tests" / "fixtures" / "make_synthetic_klines.py")
BD = _load("build_dataset", ROOT / "scripts" / "build_dataset.py")
DR = _load("data_report", ROOT / "scripts" / "data_report.py")

BASE_CFG = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
HORIZONS = [int(h) for h in BASE_CFG["horizons_bars"]]          # [12, 72, 288]
STRIDE = int(BASE_CFG["origin_stride_bars"])                     # 12
BAR_NS = D.BAR_NS
SYMBOL = SYN.SYNTH_CONFIG["symbol"]
NUMERIC = list(D.NUMERIC_COLUMNS)
FAKE_GIT = {"sha": "a" * 40, "dirty": False}
MS_CLOSE = pd.Timedelta(299_999, unit="ms")
US_CLOSE = pd.Timedelta(299_999_999, unit="us")

# Synthetic raw tree (52 days, so the 22-day HAR warm-up completes inside train) and a split config inside it.
FIRST_DAY, LAST_DAY, US_FROM = "2024-11-20", "2025-01-10", "2025-01-01"
SPLITS = {"train": ["2024-11-20", "2024-12-25"], "val": ["2024-12-26", "2025-01-03"],
          "test": ["2025-01-04", "2025-01-10"]}
TEST_START = SPLITS["test"][0]


def _days(start: str, end: str) -> list[str]:
    return pd.date_range(start, end, freq="D").strftime("%Y-%m-%d").tolist()


def synthetic_cfg() -> dict:
    cfg = copy.deepcopy(SYN.SYNTH_CONFIG)
    days = _days(FIRST_DAY, LAST_DAY)
    cfg["path_days"] = days
    cfg["daily"] = {d: ("us" if d >= US_FROM else "ms") for d in days}
    cfg["monthly"] = {"2024-12": {"days": [d for d in days if d.startswith("2024-12")], "unit": "ms"}}
    return cfg


# ------------------------------------------------------------------------------------ helpers
def make_frame(start: str, n_bars: int, missing_ids=(), seed: int = 0,
               close_offset: pd.Timedelta = MS_CLOSE) -> pd.DataFrame:
    """Canonical bar frame per the data contract (full grid, NaN numerics on missing rows) with r and x."""
    rng = np.random.default_rng(seed)
    open_time = pd.date_range(start, periods=n_bars, freq="5min", tz="UTC").as_unit("ns")
    bar_id = open_time.asi8 // BAR_NS
    r = rng.standard_t(5, n_bars) * 1e-3
    close = 20_000.0 * np.exp(np.cumsum(r))
    open_ = np.r_[close[0], close[:-1]]
    volume = rng.lognormal(3.0, 0.5, n_bars)
    frame = pd.DataFrame({
        "open_time": open_time, "close_time": open_time + close_offset,
        "open": open_, "high": np.maximum(open_, close) * 1.0005, "low": np.minimum(open_, close) * 0.9995,
        "close": close, "volume": volume, "quote_volume": volume * close,
        "n_trades": rng.integers(100, 5000, n_bars).astype(float),
        "taker_buy_base": volume * 0.5, "taker_buy_quote": volume * close * 0.5,
    }, index=pd.Index(bar_id, name="bar_id"))
    is_missing = frame.index.isin(list(missing_ids))
    frame.loc[is_missing, NUMERIC] = np.nan
    frame["missing"] = is_missing
    frame["src_unit"] = np.where(is_missing, "", "ms")
    frame["src_file"] = np.where(is_missing, "", "synthetic.zip")
    return D.add_returns(frame[D.BAR_FRAME_COLUMNS])


def run_build(config_path: Path, raw: Path, out: Path, results: Path) -> dict:
    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BD, "git_info", lambda cwd=None: dict(FAKE_GIT))
        rc = BD.run(BD.build_parser().parse_args(["--config", str(config_path), "--raw", str(raw), "--out", str(out),
                                                  "--results", str(results), "--seed", "0"]), out=buf)
    assert rc == BD.EXIT_OK, buf.getvalue()
    meta = json.loads(next((results / "build_dataset").glob("*/meta.json")).read_text())
    manifest = json.loads((results / "test_manifest.json").read_text())
    return {"out": out, "results": results, "meta": meta, "manifest": manifest, "stdout": buf.getvalue()}


def perturb_test_period(src_tree: Path, dst_tree: Path) -> list[str]:
    """Copy the raw tree; in every daily zip dated >= TEST_START rescale prices (level AND returns) and
    volumes, and drop the first hour of the first test day (a planted gap). Pre-test files are untouched."""
    shutil.copytree(src_tree, dst_tree)
    changed: list[str] = []
    for z in sorted((dst_tree / SYMBOL / "daily").glob("*.zip")):
        date = D.parse_kline_name(z.name)["date"]
        if date < TEST_START:
            continue
        with zipfile.ZipFile(z) as zf:
            data = zf.read(zf.namelist()[0])
        skip = 0 if D._first_field_is_numeric(data) else 1
        raw = pd.read_csv(io.BytesIO(data), header=None, skiprows=skip)
        wobble = 3.0 * (1.0 + 0.01 * np.sin(np.arange(len(raw)) / 7.0))
        for col in (1, 2, 3, 4):                       # open, high, low, close
            raw[col] = raw[col].astype(float) * wobble
        for col in (5, 7, 9, 10):                      # volume, quote volume, taker volumes
            raw[col] = raw[col].astype(float) * 7.0
        if date == TEST_START:
            raw = raw.iloc[STRIDE:]                    # 00:00-00:55 UTC removed -> the 00:55 origin disappears
        csv = raw.to_csv(header=False, index=False, float_format="%.8f").encode()
        z.unlink()
        SYN.write_kline_zip(z, None, "us" if date >= US_FROM else "ms", csv_bytes=csv)
        SYN.write_checksum(z)
        changed.append(z.name)
    return changed


def independent_x_and_missing(tree: dict) -> tuple[pd.Series, pd.Series]:
    """Squared log returns and the missing flag on the full grid, straight from the raw zips."""
    raw = pd.concat([D.read_kline_zip(p) for p in sorted(tree["daily"])], ignore_index=True)
    bar_id = raw["open_time"].dt.as_unit("ns").astype("int64") // BAR_NS
    close = pd.Series(raw["close"].to_numpy(), index=bar_id.to_numpy())
    grid = np.arange(close.index.min(), close.index.max() + 1)
    close = close.reindex(grid)
    return np.log(close).diff() ** 2, close.isna()


# ------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def tree_a(tmp_path_factory) -> dict:
    return SYN.make_synthetic_tree(tmp_path_factory.mktemp("raw_a"), seed=0, cfg=synthetic_cfg())


@pytest.fixture(scope="module")
def tree_b(tree_a, tmp_path_factory) -> dict:
    dst = tmp_path_factory.mktemp("raw_b") / "tree"
    return {"out": str(dst), "changed": perturb_test_period(Path(tree_a["out"]), dst)}


@pytest.fixture(scope="module")
def config_path(tmp_path_factory) -> Path:
    cfg = copy.deepcopy(BASE_CFG)
    cfg["assets"] = [SYMBOL]
    cfg["splits"] = SPLITS
    path = tmp_path_factory.mktemp("cfg") / "audit.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture(scope="module")
def built_a(tree_a, config_path, tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("build_a")
    return run_build(config_path, Path(tree_a["out"]), base / "processed", base / "results")


@pytest.fixture(scope="module")
def built_b(tree_b, config_path, tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("build_b")
    return run_build(config_path, Path(tree_b["out"]), base / "processed", base / "results")


# ------------------------------------------------------------------------------------ A. rolling semantics
def test_trailing_sum_is_right_closed_and_inclusive_of_the_current_row():
    s = pd.Series(np.arange(1.0, 7.0))
    got = trailing_sum(s, 3, 0.0).to_numpy()
    np.testing.assert_array_equal(got, [np.nan, np.nan, 6.0, 9.0, 12.0, 15.0])     # sum of rows i-2 .. i
    bumped = s.copy()
    bumped.iloc[4] = 1e6
    np.testing.assert_array_equal(trailing_sum(bumped, 3, 0.0).to_numpy()[:4], got[:4])  # row 4 never reaches row 3


# ------------------------------------------------------------------------------------ B. single-bar perturbation at k+1
def test_perturbing_only_bar_k_plus_1_leaves_every_feature_at_origin_k_unchanged():
    n = 30 * D.BARS_PER_DAY
    first = int(pd.Timestamp("2023-01-01", tz="UTC").value // BAR_NS)
    gaps = [first + 3000, *range(first + 4000, first + 4004)]
    frame = make_frame("2023-01-01", n, missing_ids=gaps, seed=11)
    feats = make_features(frame, BASE_CFG)
    origins = feats.index
    after_gaps = {int(origins[origins > g][0]) for g in gaps}
    cands = origins[(origins > first + 5000) & (origins < origins[-2])]
    picks = sorted(after_gaps | {int(k) for k in np.random.default_rng(5).choice(cands, 8, replace=False)}
                   | {int(origins[-2])})
    wild = [1e5, 2e5, 5e4, 1.5e5, 1e6, 1e11, 9e6, 5e5, 5e10]
    for k in picks:
        for variant in ("values", "missing_flag"):
            pert = frame.drop(columns=["r", "x"]).copy()
            if variant == "values":
                pert.loc[k + 1, NUMERIC] = wild
                pert.loc[k + 1, "missing"] = False
            else:
                pert.loc[k + 1, NUMERIC] = np.nan
                pert.loc[k + 1, "missing"] = True
            got = make_features(D.add_returns(pert), BASE_CFG)
            pd.testing.assert_frame_equal(got.loc[[k]], feats.loc[[k]])                 # nothing at k moved
            nxt = k + STRIDE                                                            # the next origin does see k+1
            assert not got.loc[[nxt]].equals(feats.loc[[nxt]]), (k, variant)


# ------------------------------------------------------------------------------------ C. x series: NaN, not filled
def test_x_is_nan_at_a_gap_and_the_bar_after_and_the_calibrator_voids_on_it():
    first = int(pd.Timestamp("2023-02-01", tz="UTC").value // BAR_NS)
    gap = [first + 300, first + 301, first + 302]
    frame = make_frame("2023-02-01", 600, missing_ids=gap, seed=2)
    x, close = frame["x"].to_numpy(), frame["close"].to_numpy()
    assert set(np.flatnonzero(np.isnan(x)).tolist()) == {0, 300, 301, 302, 303}
    assert x[304] == pytest.approx(np.log(close[304] / close[303]) ** 2, rel=1e-12)   # plain one-bar increment
    assert np.isnan(x[303])                                                            # not bridged over the gap
    feats = make_features(frame, BASE_CFG)
    k = int(feats.index[feats.index > gap[-1]][0])
    assert np.isnan(feats.at[k, "rv_1h"]) and np.isnan(feats.at[k, "ret_1h"]) and np.isnan(feats.at[k, "logvol_1h"])

    def run(series: np.ndarray) -> EarlyFeedbackCalibrator:
        cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=12, eta=0.05, integrator="delayed")
        origin = 299
        for j in range(290, origin + 1):
            cal.observe_bar(j, series[j])
        cal.issue(origin, base_log_upper=math.log(1e-2))     # far above any partial sum here: never a miss
        for j in range(origin + 1, origin + 13):
            cal.observe_bar(j, series[j])                      # np.float64 values, as the parquet/numpy path yields
        return cal

    cal = run(x)
    f = cal.forecasts[0]
    assert f.void and f.resolved and f.credited == 0.0 and cal.theta == 0.0
    # a zero fill of the gap (what a forward-filled close would produce) silently turns the same forecast into a
    # covered one and moves theta; this is the failure mode the NaN contract prevents
    cal2 = run(np.nan_to_num(x, nan=0.0))
    f2 = cal2.forecasts[0]
    assert (not f2.void) and f2.resolved and f2.err == 0 and cal2.theta != 0.0


# ------------------------------------------------------------------------------------ D. labels for every horizon
def test_labels_for_every_horizon_match_independent_forward_sums_from_the_raw_zips(built_a, tree_a):
    x, missing = independent_x_and_missing(tree_a)
    rows = pd.concat([pd.read_parquet(built_a["out"] / "train.parquet"),
                      pd.read_parquet(built_a["out"] / "val.parquet")], ignore_index=True)
    k = rows["bar_id"].to_numpy()
    assert (k <= x.index.max() - max(HORIZONS)).all()
    for h in HORIZONS:
        y_name, void_name, log_name = label_names(h)
        fwd = x.rolling(h).sum()                                   # fwd[j] = sum x[j-h+1 .. j], NaN if any NaN
        n_missing = missing.astype(float).rolling(h).sum()
        y_exp = fwd.reindex(k + h).to_numpy()                      # window (k, k+h]
        void_exp = n_missing.reindex(k + h).to_numpy() > 0
        got_void = rows[void_name].to_numpy(dtype=bool)
        np.testing.assert_array_equal(got_void, void_exp)
        ok = ~got_void
        assert ok.sum() > 0.9 * len(rows)
        np.testing.assert_allclose(rows.loc[ok, y_name].to_numpy(), y_exp[ok], rtol=1e-10, atol=0)
        np.testing.assert_allclose(rows.loc[ok, log_name].to_numpy(), np.log(y_exp[ok]), rtol=1e-10, atol=0)
        assert np.isnan(rows.loc[~ok, y_name]).all()
        # the window shifted one bar earlier (i.e. including the origin bar k) is NOT what was stored
        shifted = fwd.reindex(k + h - 1).to_numpy()
        both = ok & np.isfinite(shifted)
        assert np.max(np.abs(rows.loc[both, y_name].to_numpy() - shifted[both])) > 0


# ------------------------------------------------------------------------------------ E. test-period contamination
def test_train_val_and_scaler_are_byte_identical_when_test_period_raw_files_change(built_a, built_b, tree_b):
    assert tree_b["changed"] == [f"{SYMBOL}-5m-{d}.zip" for d in _days(TEST_START, LAST_DAY)]
    for name in ("train.parquet", "val.parquet"):
        assert (built_a["out"] / name).read_bytes() == (built_b["out"] / name).read_bytes(), name
    sa = json.loads((built_a["out"] / "scaler.json").read_text())
    sb = json.loads((built_b["out"] / "scaler.json").read_text())
    sa.pop("run_id"), sb.pop("run_id")
    assert sa == sb
    for name in ("train", "val"):
        assert built_a["meta"]["outputs"][name]["sha256"] == built_b["meta"]["outputs"][name]["sha256"]
        assert built_a["meta"]["counts"][name] == built_b["meta"]["counts"][name]
    # the perturbation did reach the sealed split, so the equalities above are not vacuous
    assert built_a["manifest"]["sha256"] != built_b["manifest"]["sha256"]
    assert built_b["manifest"]["n_rows"] == built_a["manifest"]["n_rows"] - 1      # the planted gap removed one origin
    assert TEST_START in built_b["meta"]["per_symbol"][SYMBOL]["qa"]["unknown_gap_days"]


# ------------------------------------------------------------------------------------ F. base.yaml boundaries
@pytest.mark.parametrize("close_offset", [MS_CLOSE, US_CLOSE], ids=["ms", "us"])
@pytest.mark.parametrize("start,lower,upper,boundary", [
    ("2022-12-28", "train", "val", "2023-01-01"),
    ("2023-12-28", "val", "test", "2024-01-01"),
])
def test_base_config_boundary_purge_and_issue_time_semantics(start, lower, upper, boundary, close_offset):
    frame = make_frame(start, 7 * D.BARS_PER_DAY, seed=3, close_offset=close_offset)
    table = BD.assemble_rows(frame, SYMBOL, BASE_CFG)
    b = pd.Timestamp(boundary, tz="UTC")
    unit = BAR_DURATION - close_offset                                   # 1 ms or 1 us
    kept_lower = table[(table["split"] == lower) & table["keep"]]
    assert len(kept_lower) > 0
    for h in HORIZONS:
        assert (kept_lower["close_time"] + h * BAR_DURATION < b).all(), h
    # not over-purged: the last kept origin's 24h window ends exactly at the boundary
    assert kept_lower["close_time"].max() + max(HORIZONS) * BAR_DURATION + unit == b
    assert int(((table["split"] == lower) & ~table["keep"]).sum()) == max(HORIZONS) // STRIDE
    # the origin closing at 23:59:59.999 of the last day is issued at 00:00 of the next split: dropped, every H
    edge = table[table["close_time"] == b - unit]
    assert len(edge) == 1 and edge["split"].iloc[0] == lower and not bool(edge["keep"].iloc[0])
    assert pd.Timestamp((int(edge.index[0]) + 1) * BAR_NS, unit="ns", tz="UTC") == b
    # the first kept upper-split origin closes one hour into the new split
    kept_upper = table[(table["split"] == upper) & table["keep"]]
    assert kept_upper["close_time"].min() == b + pd.Timedelta(hours=1) - unit


# ------------------------------------------------------------------------------------ G. data_report scope
def test_data_report_never_hands_test_period_bars_to_feature_or_label_code(tree_a, config_path, tmp_path):
    cutoff = pd.Timestamp(TEST_START, tz="UTC")
    seen_frames: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    seen_detailed: list[tuple[str, ...]] = []
    real_rows, real_counts = BD.assemble_rows, BD.split_counts

    def spy_rows(frame, symbol, cfg):
        seen_frames.append((frame["open_time"].max(), frame["close_time"].max()))
        return real_rows(frame, symbol, cfg)

    def spy_counts(table, horizons, detailed):
        seen_detailed.append(tuple(detailed))
        return real_counts(table, horizons, detailed)

    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BD, "git_info", lambda cwd=None: dict(FAKE_GIT))
        mp.setattr(BD, "assemble_rows", spy_rows)
        mp.setattr(BD, "split_counts", spy_counts)
        rc = DR.run(DR.build_parser().parse_args(["--config", str(config_path), "--raw", tree_a["out"],
                                                  "--report", str(tmp_path / "r.md"),
                                                  "--results", str(tmp_path / "res")]), out=buf)
    assert rc == 0, buf.getvalue()
    assert seen_frames and all(o < cutoff and c < cutoff for o, c in seen_frames)
    assert seen_detailed and all("test" not in d for d in seen_detailed)
    tail = (tmp_path / "r.md").read_text().split("## Usable counts", 1)[1]
    assert "| test |" not in tail


# ------------------------------------------------------------------------------------ H. static guards
PHASE1_FILES = [ROOT / "src" / "evf" / n for n in ("data.py", "features.py", "labels.py", "splits.py")] + \
               [ROOT / "scripts" / "build_dataset.py", ROOT / "scripts" / "data_report.py"]


def test_static_guards_no_parquet_reader_no_centered_backward_or_filled_windows():
    readers = ("read_parquet", "read_table", "ParquetFile", "ParquetDataset", "read_metadata", "read_schema",
               "read_pandas")
    lookahead = (r"center\s*=\s*True", r"\.shift\(\s*-", r"\.ffill\(", r"\.bfill\(", r"\.interpolate\(",
                 r"fillna\(\s*method", r"closed\s*=\s*['\"](left|both|neither)['\"]")
    for path in PHASE1_FILES:
        src = path.read_text()
        for tok in readers:
            assert tok not in src, (path.name, tok)
        for pat in lookahead:
            assert re.search(pat, src) is None, (path.name, pat)
