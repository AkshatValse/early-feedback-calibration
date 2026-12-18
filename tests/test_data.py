"""Tests for src/evf/data.py, scripts/download_binance.py and the synthetic fixture writer.

Everything runs on synthetic zips written to a temp dir; no network, no real data, nothing under
data/processed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

from evf import data as D

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod            # dataclasses resolve string annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


SYN = _load("make_synthetic_klines", ROOT / "tests" / "fixtures" / "make_synthetic_klines.py")
DL = _load("download_binance", ROOT / "scripts" / "download_binance.py")

KNOWN_GAPS = ["2024-12-31"]


# ------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("synth")
    return SYN.make_synthetic_tree(out, seed=0)


@pytest.fixture(scope="module")
def daily_raw(tree) -> list[pd.DataFrame]:
    return [D.read_kline_zip(p) for p in tree["daily"]]


@pytest.fixture(scope="module")
def monthly_raw(tree) -> pd.DataFrame:
    return D.read_kline_zip(tree["monthly"][0])


@pytest.fixture(scope="module")
def frame(daily_raw) -> pd.DataFrame:
    return D.build_bar_frame(daily_raw)


def _rows(n: int = 12, date: str = "2024-12-30") -> pd.DataFrame:
    return SYN.make_rows(np.random.default_rng(1), date, n, SYN.SYNTH_CONFIG)


# ------------------------------------------------------------------------------------ fixture writer
def test_fixture_tree_layout_and_checksum_format(tree):
    assert len(tree["daily"]) == 4 and len(tree["monthly"]) == 1 and len(tree["checksums"]) == 5
    for zpath in tree["daily"] + tree["monthly"]:
        zpath = Path(zpath)
        assert zpath.exists()
        cpath = zpath.with_name(zpath.name + ".CHECKSUM")
        raw = cpath.read_bytes()
        assert re.fullmatch(rb"[0-9a-f]{64}  " + re.escape(zpath.name.encode()), raw)   # no newline
        assert len(raw) == (91 if "/daily/" in zpath.as_posix() else 88)
        assert D.verify_checksum(zpath, cpath)
        with zipfile.ZipFile(zpath) as zf:
            assert zf.namelist() == [zpath.stem + ".csv"]
    assert (Path(tree["out"]) / "synthetic_manifest.json").exists()


def test_fixture_is_deterministic_in_seed(tmp_path):
    a = SYN.make_synthetic_tree(tmp_path / "a", seed=3)
    b = SYN.make_synthetic_tree(tmp_path / "b", seed=3)
    c = SYN.make_synthetic_tree(tmp_path / "c", seed=4)
    sa = [v["sha256"] for v in a["files"].values()]
    sb = [v["sha256"] for v in b["files"].values()]
    sc = [v["sha256"] for v in c["files"].values()]
    assert sa == sb and sa != sc


# ------------------------------------------------------------------------------------ units
@pytest.mark.parametrize("value,unit", [(1_735_689_600_000, "ms"), (1_577_836_800_000, "ms"),
                                        (1_735_689_600_000_000, "us"), (10**15, "us"), (10**16, "us")])
def test_detect_unit_accepts(value, unit):
    assert D.detect_unit(value) == unit


@pytest.mark.parametrize("value", [0, 10**12 - 1, 10**13, 5 * 10**13, 10**14, 10**15 - 1, 10**16 + 1])
def test_detect_unit_rejects(value):
    with pytest.raises(ValueError):
        D.detect_unit(value)


def test_detect_unit_array_rejects_mixed_units():
    with pytest.raises(ValueError, match="mixed"):
        D.detect_unit_array(np.array([1_735_689_600_000, 1_735_689_600_000_000]), src="f.zip")


# ------------------------------------------------------------------------------------ read_kline_zip
def test_read_ms_file(tree, daily_raw):
    df = daily_raw[0]
    assert len(df) == 288
    assert (df["src_unit"] == "ms").all()
    assert str(df["open_time"].dtype) == "datetime64[ns, UTC]"
    assert str(df["close_time"].dtype) == "datetime64[ns, UTC]"
    assert df["open_time"].iloc[0] == pd.Timestamp("2024-12-30 00:00", tz="UTC")
    assert df["close_time"].iloc[0] == pd.Timestamp("2024-12-30 00:04:59.999", tz="UTC")
    assert (df["src_file"] == "BTCUSDT-5m-2024-12-30.zip").all()
    assert (df["src_kind"] == "daily").all()
    assert df.attrs["symbol"] == "BTCUSDT" and df.attrs["kind"] == "daily"
    for col in D.NUMERIC_COLUMNS:
        assert df[col].dtype == np.float64
    assert (df["ignore"] == 0).all()


def test_read_us_file_with_header(tree, daily_raw):
    df = daily_raw[2]
    assert df["src_file"].iloc[0] == "BTCUSDT-5m-2025-01-01.zip"
    assert len(df) == 288                                   # header row skipped
    assert (df["src_unit"] == "us").all()
    assert df["open_time"].iloc[0] == pd.Timestamp("2025-01-01 00:00", tz="UTC")
    assert df["close_time"].iloc[0] == pd.Timestamp("2025-01-01 00:04:59.999999", tz="UTC")
    assert int(df["open_time_raw"].iloc[0]) == 1_735_689_600_000_000


def test_read_gap_file(daily_raw):
    df = daily_raw[1]
    assert len(df) == 264
    steps = np.diff(df["open_time_raw"].to_numpy())
    assert (steps == 300_000).sum() == 262 and (steps == 300_000 * 25).sum() == 1


def test_read_matches_written_values(tree, daily_raw):
    """Round trip: the parsed closes equal the generator's path (8-decimal formatting)."""
    rows = SYN.make_rows(np.random.default_rng(0), "2024-12-29", 288 * 5, SYN.SYNTH_CONFIG)
    day = SYN.rows_for_day(rows, "2024-12-30")
    np.testing.assert_allclose(daily_raw[0]["close"].to_numpy(), day["close"].to_numpy(), rtol=0, atol=1e-8)
    assert (daily_raw[0]["n_trades"].to_numpy() == day["number_of_trades"].to_numpy()).all()


def _write(tmp_path, name, rows, unit, **kw) -> Path:
    p = tmp_path / name
    SYN.write_kline_zip(p, rows, unit, **kw)
    return p


def test_read_rejects_mixed_units(tmp_path):
    rows = _rows()
    csv = SYN.format_csv(rows, "ms").decode().splitlines()
    csv[3] = csv[3].replace(str(rows["open_time"].iloc[3]), str(rows["open_time"].iloc[3] * 1000), 1)
    p = _write(tmp_path, "BTCUSDT-5m-2024-12-30.zip", rows, "ms", csv_bytes="\n".join(csv).encode())
    with pytest.raises(ValueError, match="mixed timestamp units"):
        D.read_kline_zip(p)


def test_read_rejects_bad_span_unless_allowed(tmp_path):
    rows = _rows()
    rows.loc[5, "close_time"] = rows.loc[5, "open_time"] + 200_000       # early-closed bar
    p = _write(tmp_path, "BTCUSDT-5m-2024-12-30.zip", rows, "ms")
    with pytest.raises(ValueError, match="close_time - open_time"):
        D.read_kline_zip(p)
    df = D.read_kline_zip(p, allow_short_bars=True)
    assert df.attrs["n_short_bars"] == 1
    assert df["close_time"].iloc[5] == df["open_time"].iloc[5] + pd.Timedelta(milliseconds=200_000)


def test_read_rejects_duplicate_and_misaligned_open_time(tmp_path):
    rows = _rows()
    dup = pd.concat([rows, rows.iloc[[4]]], ignore_index=True).sort_values("open_time")
    p = _write(tmp_path, "BTCUSDT-5m-2024-12-30.zip", dup, "ms")
    with pytest.raises(ValueError, match="strictly increasing"):
        D.read_kline_zip(p)
    rows2 = _rows()
    rows2.loc[2, "open_time"] += 1
    rows2.loc[2, "close_time"] += 1
    p2 = _write(tmp_path, "BTCUSDT-5m-2024-12-31.zip", rows2, "ms")
    with pytest.raises(ValueError, match="5-minute grid"):
        D.read_kline_zip(p2)


def test_read_rejects_wrong_column_count_and_out_of_range_timestamps(tmp_path):
    rows = _rows()
    p = _write(tmp_path, "BTCUSDT-5m-2024-12-30.zip", rows, "ms", csv_bytes=b"1,2,3\n4,5,6\n")
    with pytest.raises(ValueError, match="12 columns"):
        D.read_kline_zip(p)
    rows_ns = rows.copy()
    rows_ns["open_time"] = rows_ns["open_time"] * 1_000_000      # nanoseconds: rejected
    rows_ns["close_time"] = rows_ns["close_time"] * 1_000_000
    p2 = _write(tmp_path, "BTCUSDT-5m-2024-12-31.zip", rows_ns, "ms",
                csv_bytes=SYN.format_csv(rows_ns, "ms"))
    with pytest.raises(ValueError, match="outside"):
        D.read_kline_zip(p2)


# ------------------------------------------------------------------------------------ build_bar_frame
def test_bar_frame_full_grid_and_dtypes(frame):
    assert list(frame.columns) == D.BAR_FRAME_COLUMNS
    assert frame.index.name == "bar_id" and frame.index.dtype == np.int64
    assert len(frame) == 4 * 288
    ids = frame.index.to_numpy()
    assert (np.diff(ids) == 1).all()
    assert ids[0] == pd.Timestamp("2024-12-30", tz="UTC").value // D.BAR_NS
    assert frame["open_time"].iloc[0] == pd.Timestamp("2024-12-30 00:00", tz="UTC")
    assert frame["open_time"].iloc[-1] == pd.Timestamp("2025-01-02 23:55", tz="UTC")
    assert str(frame["open_time"].dtype) == "datetime64[ns, UTC]"
    assert str(frame["close_time"].dtype) == "datetime64[ns, UTC]"
    assert frame["missing"].dtype == bool
    for col in D.NUMERIC_COLUMNS:
        assert frame[col].dtype == np.float64
    assert frame.attrs["symbol"] == "BTCUSDT"


def test_bar_frame_missing_slots(frame, tree):
    miss = frame[frame["missing"]]
    assert len(miss) == 24
    assert miss["open_time"].iloc[0] == pd.Timestamp(tree["gap"]["start"])
    assert miss["open_time"].iloc[-1] == pd.Timestamp("2024-12-31 03:55", tz="UTC")
    assert miss[D.NUMERIC_COLUMNS].isna().all().all()
    assert (miss["src_unit"] == "").all() and (miss["src_file"] == "").all()
    assert (miss["close_time"] == miss["open_time"] + pd.Timedelta(D.BAR_NS - 1, unit="ns")).all()
    present = frame[~frame["missing"]]
    assert present[D.NUMERIC_COLUMNS].notna().all().all()
    assert present["src_unit"].value_counts().to_dict() == {"ms": 2 * 288 - 24, "us": 2 * 288}
    assert set(present["src_file"]) == {Path(p).name for p in tree["daily"]}
    assert frame.attrs["dedup"]["n_duplicate_bar_ids"] == 0


def test_bar_frame_dedup_prefers_daily(daily_raw, monthly_raw, tree, frame):
    both = D.build_bar_frame(daily_raw + [monthly_raw])
    assert len(both) == 5 * 288                             # monthly adds 2024-12-29
    assert both["open_time"].iloc[0] == pd.Timestamp("2024-12-29", tz="UTC")
    day29 = both[both["open_time"] < pd.Timestamp("2024-12-30", tz="UTC")]
    assert (day29["src_file"] == "BTCUSDT-5m-2024-12.zip").all() and not day29["missing"].any()
    overlap = both.loc[frame.index]
    assert (overlap["src_file"] == frame["src_file"]).all()  # every overlapping row comes from daily
    pd.testing.assert_frame_equal(overlap[D.NUMERIC_COLUMNS], frame[D.NUMERIC_COLUMNS])
    dis = tree["disagreement"]
    bar = pd.Timestamp(dis["open_time"]).value // D.BAR_NS
    assert both.at[bar, "close"] == pytest.approx(dis["daily_close"], abs=1e-8)
    assert both.at[bar, "close"] != pytest.approx(dis["monthly_close"], abs=1e-8)
    assert both["missing"].sum() == 24                       # the gap is in both sources
    dd = both.attrs["dedup"]
    assert dd["n_duplicate_bar_ids"] == 2 * 288 - 24 and dd["n_rows_dropped"] == 2 * 288 - 24
    assert dd["n_disagreeing"] == 1
    rec = dd["disagreements"][0]
    assert rec["bar_id"] == bar and rec["kept_file"].endswith("2024-12-30.zip") and rec["column"] == "close"
    # order of inputs must not matter
    both2 = D.build_bar_frame([monthly_raw] + daily_raw[::-1])
    pd.testing.assert_frame_equal(both2, both)


def test_bar_frame_mixed_symbols_rejected(daily_raw):
    other = daily_raw[0].copy()
    other.attrs = dict(daily_raw[0].attrs, symbol="ETHUSDT")
    with pytest.raises(ValueError, match="mix symbols"):
        D.build_bar_frame([daily_raw[0], other])
    with pytest.raises(ValueError):
        D.build_bar_frame([])


def test_bar_frame_start_end_bounds(daily_raw):
    f = D.build_bar_frame(daily_raw, start="2024-12-31", end="2025-01-01")
    assert f["open_time"].iloc[0] == pd.Timestamp("2024-12-31", tz="UTC")
    assert f["open_time"].iloc[-1] == pd.Timestamp("2025-01-01 23:55", tz="UTC")
    assert len(f) == 2 * 288
    f2 = D.build_bar_frame(daily_raw, start="2024-12-29", end="2025-01-03 00:10")
    assert f2["open_time"].iloc[0] == pd.Timestamp("2024-12-29", tz="UTC")
    assert f2["open_time"].iloc[-1] == pd.Timestamp("2025-01-03 00:10", tz="UTC")
    assert f2["missing"].iloc[:288].all() and f2["missing"].iloc[-3:].all()
    f3 = D.build_bar_frame(daily_raw, start="2024-12-30 10:02", end="2024-12-30 10:30")
    assert f3["open_time"].iloc[0] == pd.Timestamp("2024-12-30 10:05", tz="UTC")
    assert len(f3) == 6
    with pytest.raises(ValueError, match="empty range"):
        D.build_bar_frame(daily_raw, start="2025-01-05", end="2025-01-04")


# ------------------------------------------------------------------------------------ returns / origins
def test_add_returns(frame):
    f = D.add_returns(frame)
    assert "r" not in frame.columns                          # input untouched
    close = frame["close"].to_numpy()
    expect = np.full(len(f), np.nan)
    expect[1:] = np.log(close[1:] / close[:-1])
    valid = ~np.isnan(expect)
    np.testing.assert_allclose(f["r"].to_numpy()[valid], expect[valid])
    np.testing.assert_allclose(f["x"].to_numpy()[valid], expect[valid] ** 2)
    assert np.isnan(f["r"].iloc[0])
    miss = frame["missing"].to_numpy()
    gap = np.flatnonzero(miss)
    assert np.isnan(f["r"].to_numpy()[gap]).all()
    assert np.isnan(f["r"].iloc[gap[-1] + 1])                # first bar after the gap: k-1 missing
    assert not np.isnan(f["r"].iloc[gap[-1] + 2])
    assert not np.isnan(f["r"].iloc[gap[0] - 1])             # last bar before the gap is fine
    assert f["r"].isna().sum() == 24 + 1 + 1
    assert (f["x"].dropna() >= 0).all()


def test_origin_mask_is_last_bar_of_each_clock_hour(frame):
    m = D.origin_mask(frame)
    assert m.dtype == bool and m.index.equals(frame.index)
    assert m.sum() == 4 * 24
    slot_end = frame["open_time"] + pd.Timedelta(minutes=5)
    assert ((slot_end.dt.minute == 0) & (slot_end.dt.second == 0)).to_numpy().tolist() == m.tolist()
    assert (frame.loc[m, "open_time"].dt.minute == 55).all()
    m2 = D.origin_mask(frame, stride_bars=288)
    assert m2.sum() == 4 and (frame.loc[m2, "open_time"].dt.hour == 23).all()
    with pytest.raises(ValueError):
        D.origin_mask(frame, stride_bars=0)


# ------------------------------------------------------------------------------------ qa_report
def test_qa_report_on_fixture(frame, tree):
    rep = D.qa_report(frame, KNOWN_GAPS)
    assert rep["n_bars"] == 4 * 288 and rep["n_missing"] == 24 and rep["n_present"] == 4 * 288 - 24
    assert rep["rows_per_day_violations"] == [
        {"date": "2024-12-31", "n_present": 264, "grid_slots": 288, "edge": False, "in_known_gap_dates": True}]
    assert rep["span_violations"] == []
    assert len(rep["gaps"]) == 1
    g = rep["gaps"][0]
    assert g["n_bars"] == 24 and g["dates"] == ["2024-12-31"] and g["known"] is True
    assert g["start"] == tree["gap"]["start"] and g["end"] == "2024-12-31T03:55:00+00:00"
    assert g["end_bar_id"] - g["start_bar_id"] == 23
    assert rep["gap_days"] == {"2024-12-31": {"n_missing": 24, "known": True}}
    assert rep["unknown_gap_days"] == [] and rep["known_gap_days_without_gaps"] == []
    assert rep["unit_counts"] == {"ms": 2 * 288 - 24, "us": 2 * 288}
    assert rep["duplicate_counts"] == {"n_duplicate_bar_ids": 0, "n_rows_dropped": 0, "n_disagreeing": 0}
    assert rep["zero_volume_count"] == 0
    assert rep["ok"] is True
    json.dumps(rep)                                          # serializable

    rep2 = D.qa_report(frame, ["2023-03-24"])
    assert rep2["gaps"][0]["known"] is False and rep2["unknown_gap_days"] == ["2024-12-31"]
    assert rep2["ok"] is False


def test_qa_report_span_zero_volume_and_duplicates(daily_raw, monthly_raw, tmp_path):
    rows = _rows(24)
    rows.loc[7, "close_time"] = rows.loc[7, "open_time"] + 100_000
    rows.loc[9, "volume"] = 0.0
    p = _write(tmp_path, "BTCUSDT-5m-2024-12-30.zip", rows, "ms")
    f = D.build_bar_frame([D.read_kline_zip(p, allow_short_bars=True)])
    rep = D.qa_report(f, [])
    assert len(rep["span_violations"]) == 1
    v = rep["span_violations"][0]
    assert v["span_ns"] == 100_000 * 1_000_000 and v["expected_ns"] == 299_999 * 1_000_000
    assert v["open_time"] == "2024-12-30T00:35:00+00:00"
    assert rep["zero_volume_count"] == 1
    assert rep["rows_per_day_violations"][0]["edge"] is True   # 24 slots in the grid for that day
    assert rep["ok"] is False
    both = D.build_bar_frame(daily_raw + [monthly_raw])
    rep3 = D.qa_report(both, KNOWN_GAPS)
    assert rep3["duplicate_counts"] == {"n_duplicate_bar_ids": 552, "n_rows_dropped": 552, "n_disagreeing": 1}


# ------------------------------------------------------------------------------------ checksums
def test_sha256_and_verify_checksum(tree, tmp_path):
    z = Path(tree["daily"][0])
    c = z.with_name(z.name + ".CHECKSUM")
    assert D.sha256_of_file(z) == hashlib.sha256(z.read_bytes()).hexdigest()
    assert D.verify_checksum(z, c) is True
    bad = tmp_path / z.name
    bad.write_bytes(z.read_bytes() + b"x")
    assert D.verify_checksum(bad, c) is False
    renamed = tmp_path / "other.zip"
    renamed.write_bytes(z.read_bytes())
    assert D.verify_checksum(renamed, c) is False            # file name in CHECKSUM does not match
    bare = tmp_path / "bare.CHECKSUM"
    bare.write_text(D.sha256_of_file(z) + "\n")              # digest only, trailing newline tolerated
    assert D.verify_checksum(renamed, bare) is True
    malformed = tmp_path / "bad.CHECKSUM"
    malformed.write_text("not a checksum")
    with pytest.raises(ValueError, match="malformed"):
        D.verify_checksum(z, malformed)
    assert D.parse_checksum_text("ABCDEF" * 10 + "abcd" + " *x.zip") == (("abcdef" * 10 + "abcd"), "x.zip")


# ------------------------------------------------------------------------------------ downloader
class FakeFetch:
    """Serves the synthetic tree from memory; records every URL; raises if forbidden."""

    def __init__(self, tree: dict, base_url: str = DL.DEFAULT_BASE_URL, forbid: bool = False):
        self.calls: list[str] = []
        self.forbid = forbid
        self.files: dict[str, bytes] = {}
        self.overrides: dict[str, bytes] = {}
        for z in tree["daily"] + tree["monthly"]:
            z = Path(z)
            kind = "daily" if "/daily/" in z.as_posix() else "monthly"
            key = DL.KEY_TEMPLATE.format(kind=kind, symbol=tree["symbol"], interval="5m", name=z.name)
            self.files[DL.join_url(base_url, key)] = z.read_bytes()
            self.files[DL.join_url(base_url, key + ".CHECKSUM")] = z.with_name(z.name + ".CHECKSUM").read_bytes()

    def __call__(self, url: str, timeout: float) -> DL.FetchResult:
        if self.forbid:
            raise AssertionError(f"network call attempted: {url}")
        self.calls.append(url)
        body = self.overrides.get(url, self.files.get(url))
        if body is None:
            return DL.FetchResult(404, b"", {})
        return DL.FetchResult(200, body, {"Last-Modified": "Wed, 08 Jan 2025 03:00:00 GMT",
                                          "ETag": '"abc123"', "Content-Length": str(len(body))})


def _args(argv: list[str] | None = None, **kw) -> argparse.Namespace:
    """CLI namespace from keyword flags (True -> bare flag, False/None -> omitted) plus raw argv."""
    extra = list(argv or [])
    for k, v in kw.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            extra.append(flag)
        elif v is not False and v is not None:
            extra += [flag, str(v)]
    return DL.build_parser().parse_args(extra)


def test_expected_names_daily_and_monthly():
    d = DL.expected_names("BTCUSDT", "2024-12-30", "2025-01-02", "daily")
    assert d == [f"BTCUSDT-5m-{x}.zip" for x in ("2024-12-30", "2024-12-31", "2025-01-01", "2025-01-02")]
    m = DL.expected_names("ETHUSDT", "2024-11-15", "2025-01-02", "monthly")
    assert m == ["ETHUSDT-5m-2024-11.zip", "ETHUSDT-5m-2024-12.zip", "ETHUSDT-5m-2025-01.zip"]
    assert len(DL.expected_names("BTCUSDT", "2020-01-01", "2025-12-31", "daily")) == 2192
    assert len(DL.expected_names("BTCUSDT", "2020-01-01", "2025-12-31", "monthly")) == 72
    with pytest.raises(ValueError):
        DL.expected_names("BTCUSDT", "2025-01-02", "2025-01-01", "daily")
    with pytest.raises(ValueError):
        DL.expected_names("BTCUSDT", "2025-01-01", "2025-01-02", "weekly")


def test_plan_files_keys_and_urls():
    p = DL.plan_files(["BTCUSDT", "ETHUSDT"], "2024-01-01", "2024-01-02", "daily", DL.DEFAULT_BASE_URL)
    assert [x.rel_path for x in p] == ["BTCUSDT/daily/BTCUSDT-5m-2024-01-01.zip", "BTCUSDT/daily/BTCUSDT-5m-2024-01-02.zip",
                                       "ETHUSDT/daily/ETHUSDT-5m-2024-01-01.zip", "ETHUSDT/daily/ETHUSDT-5m-2024-01-02.zip"]
    assert p[0].url == "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2024-01-01.zip"
    assert p[0].checksum_url == p[0].url + ".CHECKSUM"
    m = DL.plan_files(["BTCUSDT"], "2024-01-01", "2024-01-31", "monthly", "https://x/")
    assert m[0].url == "https://x/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2024-01.zip"


def test_cli_defaults_come_from_config():
    args = DL.build_parser().parse_args([])
    assert args.symbols == ["BTCUSDT", "ETHUSDT"] and args.start == "2020-01-01" and args.end == "2025-12-31"
    assert args.kind == "daily" and args.base_url == DL.DEFAULT_BASE_URL and args.list_url == DL.DEFAULT_LIST_URL


def test_dry_run_makes_no_network_call(tree, tmp_path, capsys):
    args = _args(argv=["--symbols", "BTCUSDT", "ETHUSDT"], start="2024-12-30", end="2025-01-02",
                 out=str(tmp_path / "raw"), dry_run=True)
    rc = DL.run(args, fetch_fn=FakeFetch(tree, forbid=True))
    assert rc == 0
    text = capsys.readouterr().out
    assert text.count("https://data.binance.vision/data/spot/daily/klines/") == 8
    assert "8 files" in text and "no network call" in text
    assert re.search(r"expected total ~0\.1 MB", text)
    assert not (tmp_path / "raw").exists()
    args2 = _args(argv=["--symbols", "BTCUSDT"], start="2024-12-30", end="2025-01-02",
                  out=str(tmp_path / "raw"), dry_run=True, limit=2)
    assert DL.run(args2, fetch_fn=FakeFetch(tree, forbid=True)) == 0
    assert "2 files" in capsys.readouterr().out


def test_download_verify_manifest_and_resume(tree, tmp_path, capsys):
    out = tmp_path / "raw"
    fake = FakeFetch(tree)
    args = _args(argv=["--symbols", "BTCUSDT"], start="2024-12-30", end="2025-01-02", out=str(out), sleep=0)
    assert DL.run(args, fetch_fn=fake) == 0
    assert len(fake.calls) == 8
    man = json.loads((out / "manifest.json").read_text())
    assert set(man["files"]) == {f"BTCUSDT/daily/{Path(p).name}" for p in tree["daily"]}
    e = man["files"]["BTCUSDT/daily/BTCUSDT-5m-2024-12-31.zip"]
    assert e["url"].endswith("/BTCUSDT-5m-2024-12-31.zip") and e["verified"] is True
    assert e["sha256"] == tree["files"][tree["daily"][1]]["sha256"]
    assert e["size"] == Path(tree["daily"][1]).stat().st_size
    assert e["last_modified"] == "Wed, 08 Jan 2025 03:00:00 GMT" and e["etag"] == '"abc123"'
    assert e["fetched_at"] and e["status"] == "downloaded" and man["failures"] == {}
    for p in tree["daily"]:
        local = out / "BTCUSDT" / "daily" / Path(p).name
        assert local.read_bytes() == Path(p).read_bytes()
        assert D.verify_checksum(local, local.with_name(local.name + ".CHECKSUM"))
        assert D.read_kline_zip(local).attrs["kind"] == "daily"
    # resume: nothing fetched, files untouched
    mtimes = {p: p.stat().st_mtime_ns for p in out.rglob("*.zip")}
    fake2 = FakeFetch(tree, forbid=True)
    assert DL.run(args, fetch_fn=fake2) == 0
    assert "skipped=4" in capsys.readouterr().out
    assert {p: p.stat().st_mtime_ns for p in out.rglob("*.zip")} == mtimes
    # --reverify recomputes hashes locally, still no network
    assert DL.run(_args(argv=["--symbols", "BTCUSDT"], start="2024-12-30", end="2025-01-02", out=str(out),
                        sleep=0, reverify=True), fetch_fn=fake2) == 0
    # extending the range fetches only the new (monthly) files
    fake3 = FakeFetch(tree)
    args_m = _args(argv=["--symbols", "BTCUSDT"], start="2024-12-01", end="2024-12-31", out=str(out),
                   kind="monthly", sleep=0)
    assert DL.run(args_m, fetch_fn=fake3) == 0
    assert len(fake3.calls) == 2
    man = json.loads((out / "manifest.json").read_text())
    assert "BTCUSDT/monthly/BTCUSDT-5m-2024-12.zip" in man["files"] and len(man["files"]) == 5


def test_checksum_mismatch_refetches_once_then_fails(tree, tmp_path, capsys):
    out = tmp_path / "raw"
    fake = FakeFetch(tree)
    bad_url = next(u for u in fake.files if u.endswith("2024-12-31.zip.CHECKSUM"))
    fake.overrides[bad_url] = ("0" * 64 + "  BTCUSDT-5m-2024-12-31.zip").encode()
    args = _args(argv=["--symbols", "BTCUSDT"], start="2024-12-30", end="2025-01-02", out=str(out), sleep=0)
    assert DL.run(args, fetch_fn=fake) == 1
    assert fake.calls.count(bad_url) == 2                    # one re-fetch after the first mismatch
    man = json.loads((out / "manifest.json").read_text())
    rel = "BTCUSDT/daily/BTCUSDT-5m-2024-12-31.zip"
    assert rel not in man["files"] and man["failures"][rel]["reason"].startswith("sha256 mismatch")
    assert man["failures"][rel]["expected"] == "0" * 64
    assert not (out / rel).exists()                          # nothing unverified is written
    assert len(man["files"]) == 3
    assert "mismatch=1" in capsys.readouterr().out
    # fixing the server-side checksum lets a re-run complete and clears the failure
    del fake.overrides[bad_url]
    assert DL.run(args, fetch_fn=fake) == 0
    man = json.loads((out / "manifest.json").read_text())
    assert rel in man["files"] and man["failures"] == {}


def test_missing_remote_file_is_recorded_not_fatal(tree, tmp_path):
    out = tmp_path / "raw"
    fake = FakeFetch(tree)
    args = _args(argv=["--symbols", "BTCUSDT"], start="2025-01-02", end="2025-01-03", out=str(out), sleep=0)
    assert DL.run(args, fetch_fn=fake) == 0
    man = json.loads((out / "manifest.json").read_text())
    assert man["failures"]["BTCUSDT/daily/BTCUSDT-5m-2025-01-03.zip"]["reason"] == "HTTP 404"
    assert list(man["files"]) == ["BTCUSDT/daily/BTCUSDT-5m-2025-01-02.zip"]


def test_existing_verified_file_is_adopted_and_corrupt_file_moved_aside(tree, tmp_path):
    out = tmp_path / "raw"
    dest = out / "BTCUSDT" / "daily" / "BTCUSDT-5m-2024-12-30.zip"
    dest.parent.mkdir(parents=True)
    src = Path(tree["daily"][0])
    dest.write_bytes(src.read_bytes())
    dest.with_name(dest.name + ".CHECKSUM").write_bytes(src.with_name(src.name + ".CHECKSUM").read_bytes())
    corrupt = out / "BTCUSDT" / "daily" / "BTCUSDT-5m-2024-12-31.zip"
    corrupt.write_bytes(b"garbage")
    corrupt.with_name(corrupt.name + ".CHECKSUM").write_bytes(("1" * 64 + "  " + corrupt.name).encode())
    fake = FakeFetch(tree)
    args = _args(argv=["--symbols", "BTCUSDT"], start="2024-12-30", end="2024-12-31", out=str(out), sleep=0)
    assert DL.run(args, fetch_fn=fake) == 0
    assert not any("2024-12-30" in u for u in fake.calls)   # adopted without network
    man = json.loads((out / "manifest.json").read_text())
    assert man["files"]["BTCUSDT/daily/BTCUSDT-5m-2024-12-30.zip"]["status"] == "adopted"
    assert man["files"]["BTCUSDT/daily/BTCUSDT-5m-2024-12-31.zip"]["status"] == "downloaded"
    assert corrupt.read_bytes() == Path(tree["daily"][1]).read_bytes()
    aside = list(corrupt.parent.glob("BTCUSDT-5m-2024-12-31.zip.rejected-*"))
    assert len(aside) == 1 and aside[0].read_bytes() == b"garbage"   # never deleted


S3_PAGE_1 = """<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>data.binance.vision</Name><Prefix>data/spot/daily/klines/BTCUSDT/5m/</Prefix>
  <Marker></Marker><MaxKeys>2</MaxKeys><Delimiter>/</Delimiter><IsTruncated>true</IsTruncated>
  <Contents><Key>data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2024-12-30.zip</Key>
    <LastModified>2024-12-31T03:12:45.000Z</LastModified><ETag>&quot;0d1f&quot;</ETag>
    <Size>16123</Size><StorageClass>STANDARD</StorageClass></Contents>
  <Contents><Key>data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2024-12-30.zip.CHECKSUM</Key>
    <LastModified>2024-12-31T03:12:46.000Z</LastModified><ETag>&quot;0d20&quot;</ETag>
    <Size>91</Size><StorageClass>STANDARD</StorageClass></Contents>
</ListBucketResult>"""
S3_PAGE_2 = """<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>data.binance.vision</Name><Prefix>data/spot/daily/klines/BTCUSDT/5m/</Prefix>
  <Marker>data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2024-12-30.zip.CHECKSUM</Marker>
  <MaxKeys>2</MaxKeys><Delimiter>/</Delimiter><IsTruncated>false</IsTruncated>
  <Contents><Key>data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2024-12-31.zip</Key>
    <LastModified>2025-01-01T03:10:00.000Z</LastModified><ETag>&quot;0d21&quot;</ETag>
    <Size>15990</Size><StorageClass>STANDARD</StorageClass></Contents>
</ListBucketResult>"""


def test_parse_s3_listing():
    entries, truncated, marker = DL.parse_s3_listing(S3_PAGE_1)
    assert truncated is True
    assert marker == "data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2024-12-30.zip.CHECKSUM"
    assert entries[0] == {"key": "data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2024-12-30.zip",
                          "size": 16123, "last_modified": "2024-12-31T03:12:45.000Z", "etag": "0d1f"}
    entries2, truncated2, marker2 = DL.parse_s3_listing(S3_PAGE_2)
    assert truncated2 is False and marker2 is None and len(entries2) == 1
    with_next = S3_PAGE_1.replace("<IsTruncated>true</IsTruncated>",
                                  "<IsTruncated>true</IsTruncated><NextMarker>explicit</NextMarker>")
    assert DL.parse_s3_listing(with_next)[2] == "explicit"


def test_list_s3_prefix_paginates_with_exclusive_marker(tree):
    calls = []

    def fake(url: str, timeout: float) -> DL.FetchResult:
        q = parse_qs(urlparse(url).query)
        calls.append(q)
        assert q["prefix"] == ["data/spot/daily/klines/BTCUSDT/5m/"] and q["delimiter"] == ["/"]
        if "marker" not in q:
            return DL.FetchResult(200, S3_PAGE_1.encode(), {})
        assert q["marker"] == ["data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2024-12-30.zip.CHECKSUM"]
        return DL.FetchResult(200, S3_PAGE_2.encode(), {})

    entries = DL.list_s3_prefix(DL.DEFAULT_LIST_URL, "data/spot/daily/klines/BTCUSDT/5m/", fake)
    assert [e["key"].rsplit("/", 1)[-1] for e in entries] == [
        "BTCUSDT-5m-2024-12-30.zip", "BTCUSDT-5m-2024-12-30.zip.CHECKSUM", "BTCUSDT-5m-2024-12-31.zip"]
    assert len(calls) == 2
    planned = DL.plan_from_listing(["BTCUSDT"], "2024-12-30", "2025-01-02", "daily", DL.DEFAULT_BASE_URL,
                                   DL.DEFAULT_LIST_URL, fake)
    assert [p.name for p in planned] == ["BTCUSDT-5m-2024-12-30.zip", "BTCUSDT-5m-2024-12-31.zip"]
    assert planned[0].expected_bytes == 16123 + 91


def test_nothing_reads_the_sealed_test_dir():
    """Guard for the sealed-test-set rule: none of this module's code (docstring aside) names data/processed."""
    for path in (ROOT / "src" / "evf" / "data.py", ROOT / "scripts" / "download_binance.py",
                 ROOT / "tests" / "fixtures" / "make_synthetic_klines.py"):
        src = path.read_text()
        doc = ast.get_docstring(ast.parse(src), clean=False) or ""
        assert "processed" not in src.replace(doc, ""), path
