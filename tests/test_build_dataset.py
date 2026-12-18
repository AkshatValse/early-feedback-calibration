"""End-to-end tests for scripts/build_dataset.py and scripts/data_report.py on a synthetic raw tree.

No network, no real data: the raw tree (tests/fixtures/make_synthetic_klines.py, extended to 52 days
so the 22-day HAR warm-up completes), the processed outputs and the results all live in pytest temp
dirs; nothing under the repository's data/ or results/ is touched. The build's git lookup is stubbed.
The synthetic *test* parquet is inspected only through its parquet metadata (schema, row count) and its
raw bytes (sha256); its rows are never materialised here either.
"""
from __future__ import annotations

import builtins
import copy
import hashlib
import importlib.util
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml

from evf import data as D
from evf import sealed as S
from evf.features import FEATURE_COLUMNS, UNSCALED_COLUMNS
from evf.labels import label_names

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
HORIZONS = [int(h) for h in BASE_CFG["horizons_bars"]]           # [12, 72, 288]
STRIDE = int(BASE_CFG["origin_stride_bars"])                      # 12
ORIGINS_PER_DAY = D.BARS_PER_DAY // STRIDE                         # 24
BAR = pd.Timedelta(minutes=5)
SYMBOL = SYN.SYNTH_CONFIG["symbol"]

# Synthetic range and a split config whose dates fall inside it. The longest horizon (288 bars = 1 day)
# purges every origin of a split's last day; the 2-hour halt on 2024-12-31 (val) removes 2 hourly origins.
FIRST_DAY, LAST_DAY = "2024-11-20", "2025-01-10"
US_FROM = "2025-01-01"                     # files from this date use microsecond timestamps
SPLITS = {"train": ["2024-11-20", "2024-12-25"], "val": ["2024-12-26", "2025-01-03"],
          "test": ["2025-01-04", "2025-01-10"]}
GAP = SYN.SYNTH_CONFIG["gap"]              # 2024-12-31 02:00-04:00 UTC, 24 bars
PURGED_PER_SPLIT = max(HORIZONS) // STRIDE  # origins whose longest window ends after the split's last day
FAKE_GIT = {"sha": "f" * 40, "dirty": False}


def _days(start: str, end: str) -> list[str]:
    return pd.date_range(start, end, freq="D").strftime("%Y-%m-%d").tolist()


def _n_days(split: str) -> int:
    return len(_days(*SPLITS[split]))


EXPECTED_ROWS = {
    "train": _n_days("train") * ORIGINS_PER_DAY - PURGED_PER_SPLIT,
    "val": _n_days("val") * ORIGINS_PER_DAY - GAP["n_bars"] // STRIDE - PURGED_PER_SPLIT,
    "test": _n_days("test") * ORIGINS_PER_DAY - PURGED_PER_SPLIT,
}
assert EXPECTED_ROWS == {"train": 840, "val": 190, "test": 144}


def synthetic_cfg() -> dict:
    cfg = copy.deepcopy(SYN.SYNTH_CONFIG)
    days = _days(FIRST_DAY, LAST_DAY)
    cfg["path_days"] = days
    cfg["daily"] = {d: ("us" if d >= US_FROM else "ms") for d in days}
    cfg["monthly"] = {"2024-12": {"days": [d for d in days if d.startswith("2024-12")], "unit": "ms"}}
    return cfg   # gap, header file (2025-01-01) and the planted disagreement (2024-12-30 13:15) unchanged


# ------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> dict:
    return SYN.make_synthetic_tree(tmp_path_factory.mktemp("raw"), seed=0, cfg=synthetic_cfg())


@pytest.fixture(scope="module")
def config_path(tmp_path_factory) -> Path:
    cfg = copy.deepcopy(BASE_CFG)
    cfg["assets"] = [SYMBOL]
    cfg["splits"] = SPLITS
    path = tmp_path_factory.mktemp("cfg") / "synthetic.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def _args(config_path: Path, raw: Path, out: Path, results: Path, *extra: str):
    return BD.build_parser().parse_args(["--config", str(config_path), "--raw", str(raw), "--out", str(out),
                                         "--results", str(results), "--seed", "0", *extra])


class ReadSpy:
    """Stands in for every parquet-reading entry point; records and refuses any call."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError(f"parquet read during the build: {args} {kwargs}")


def _run_build(config_path: Path, raw: Path, out: Path, results: Path, *extra: str) -> dict:
    """Run build_dataset with git stubbed and parquet readers / read-mode opens of <out>/test spied."""
    spy = ReadSpy()
    test_opens: list[tuple[str, str]] = []
    real_open = builtins.open

    def spy_open(file, mode="r", *a, **k):
        if str(out / "test") in str(file) and ("r" in mode or "+" in mode):
            test_opens.append((str(file), mode))
        return real_open(file, mode, *a, **k)

    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BD, "git_info", lambda cwd=None: dict(FAKE_GIT))
        mp.setattr(pd, "read_parquet", spy)
        for name in ("read_table", "read_pandas", "ParquetFile", "ParquetDataset"):
            mp.setattr(pq, name, spy)
        mp.setattr(builtins, "open", spy_open)
        rc = BD.run(_args(config_path, raw, out, results, *extra), out=buf)
    return {"rc": rc, "out": out, "results": results, "stdout": buf.getvalue(),
            "parquet_reads": spy.calls, "test_opens": test_opens}


@pytest.fixture(scope="module")
def built(tree, config_path, tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("build")
    res = _run_build(config_path, Path(tree["out"]), base / "processed", base / "results")
    assert res["rc"] == BD.EXIT_OK, res["stdout"]
    res["meta_path"] = next((base / "results" / "build_dataset").glob("*/meta.json"))
    res["meta"] = json.loads(res["meta_path"].read_text())
    res["manifest"] = json.loads((base / "results" / "test_manifest.json").read_text())
    res["scaler"] = json.loads((base / "processed" / "scaler.json").read_text())
    res["train"] = pd.read_parquet(base / "processed" / "train.parquet")
    res["val"] = pd.read_parquet(base / "processed" / "val.parquet")
    res["bars_train"] = pd.read_parquet(base / "processed" / "bars_train.parquet")
    res["bars_val"] = pd.read_parquet(base / "processed" / "bars_val.parquet")
    return res


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(*dirs: Path) -> dict[str, str]:
    return {str(p): _sha256(p) for d in dirs for p in sorted(d.rglob("*")) if p.is_file()}


# ------------------------------------------------------------------------------------ outputs
def test_build_writes_expected_files(built):
    out, results = built["out"], built["results"]
    for rel in ("train.parquet", "val.parquet", "test/test.parquet", "scaler.json",
                "bars_train.parquet", "bars_val.parquet"):
        assert (out / rel).is_file(), rel
    assert (results / "test_manifest.json").is_file()
    assert built["meta_path"].is_file()
    assert "wrote train 840 rows, val 190 rows, test 144 rows" in built["stdout"]
    # no per-bar series of the sealed period exists anywhere under --out
    assert BD.BARS_FILES == {"train": "bars_train.parquet", "val": "bars_val.parquet"}
    assert not list(out.rglob("bars_test*")) and sorted(p.name for p in out.rglob("*.parquet")) == [
        "bars_train.parquet", "bars_val.parquet", "test.parquet", "train.parquet", "val.parquet"]


def test_parquet_schemas_match_the_contract(built):
    columns = BD.dataset_columns(HORIZONS)
    labels = [c for h in HORIZONS for c in label_names(h)]
    assert columns == ["symbol", "bar_id", "close_time", *FEATURE_COLUMNS, *labels, "split"]
    for name in ("train", "val"):
        df = built[name]
        assert list(df.columns) == columns
        assert str(df["bar_id"].dtype) == "int64"
        assert str(df["close_time"].dtype) == "datetime64[ns, UTC]"
        assert (df["symbol"] == SYMBOL).all() and (df["split"] == name).all()
        for h in HORIZONS:
            y, void, log_y = label_names(h)
            assert df[void].dtype == bool and df[y].dtype == "float64" and df[log_y].dtype == "float64"
        for c in ("hour_of_day", "day_of_week", "n_missing_lookback_7d"):
            assert str(df[c].dtype) == "int64"
    # the sealed file: schema and row count from the parquet footer only
    schema = pq.read_schema(built["out"] / "test" / "test.parquet")
    assert schema.names == columns
    assert built["manifest"]["columns"] == columns


def test_row_counts_follow_the_calendar_and_the_purge(built):
    meta = built["meta"]
    assert len(built["train"]) == EXPECTED_ROWS["train"]
    assert len(built["val"]) == EXPECTED_ROWS["val"]
    assert pq.read_metadata(built["out"] / "test" / "test.parquet").num_rows == EXPECTED_ROWS["test"]
    for name, n in EXPECTED_ROWS.items():
        assert meta["counts"][name]["n_rows"] == n
        assert meta["counts"][name]["per_symbol"] == {SYMBOL: n}
        assert meta["per_symbol"][SYMBOL]["counts"][name]["n_rows"] == n
    assert meta["counts"]["train"]["n_origins"] == _n_days("train") * ORIGINS_PER_DAY
    assert meta["counts"]["train"]["n_purged"] == PURGED_PER_SPLIT
    assert meta["counts"]["val"]["n_origins"] == _n_days("val") * ORIGINS_PER_DAY - GAP["n_bars"] // STRIDE
    assert meta["counts"]["val"]["n_purged"] == PURGED_PER_SPLIT
    # bar_ids are hourly origins (slot end on the whole hour), unique within a split, sorted
    for name in ("train", "val"):
        ids = built[name]["bar_id"].to_numpy()
        assert ((ids + 1) % STRIDE == 0).all() and len(np.unique(ids)) == len(ids) and (np.diff(ids) > 0).all()
    maxima = meta["calendar_maxima"]
    assert maxima["per_symbol_max"] == {s: _n_days(s) * ORIGINS_PER_DAY for s in SPLITS}
    assert maxima["within_maxima"] and maxima["violations"] == []


def test_no_kept_origin_has_a_window_crossing_its_split(built):
    """Independent check with plain date arithmetic on the parquet rows (no evf.splits call)."""
    ranges = {s: (pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC") + pd.Timedelta(days=1))
              for s, (a, b) in SPLITS.items()}
    for name in ("train", "val"):
        df = built[name]
        start, end = ranges[name]
        assert ((df["close_time"] >= start) & (df["close_time"] < end)).all()
        for h in HORIZONS:
            end_close = df["close_time"] + h * BAR
            assert ((end_close >= start) & (end_close < end)).all(), (name, h)
        # and the purge is not over-aggressive: the last kept origin's longest window ends exactly at the
        # split's end (slot arithmetic, independent of the ms/us close_time formatting)
        assert (int(df["bar_id"].max()) + 1 + max(HORIZONS)) * D.BAR_NS == end.value


# ------------------------------------------------------------------------------------ sealed test set
def test_test_parquet_is_hashed_in_memory_and_never_read(built):
    path = built["out"] / "test" / "test.parquet"
    manifest = built["manifest"]
    assert built["parquet_reads"] == []
    assert built["test_opens"] == []
    assert manifest["sha256"] == _sha256(path)
    assert manifest["bytes"] == path.stat().st_size
    assert manifest["n_rows"] == EXPECTED_ROWS["test"]
    assert manifest["n_rows_per_symbol"] == {SYMBOL: EXPECTED_ROWS["test"]}
    assert manifest["git"] == FAKE_GIT and manifest["run_id"] == built["meta"]["run_id"]
    assert built["meta"]["outputs"]["test"]["sha256"] == manifest["sha256"]
    # static guard: the script has no parquet-reading call at all
    source = (ROOT / "scripts" / "build_dataset.py").read_text()
    for forbidden in ("read_parquet", "read_table", "ParquetFile", "ParquetDataset", "read_pandas", "read_metadata"):
        assert forbidden not in source, forbidden
    assert re.search(r"open\(path, \"xb\"\)", source)


def test_second_run_refuses_and_changes_nothing(built, tree, config_path, tmp_path):
    out, results = built["out"], built["results"]
    before = _snapshot(out, results)
    res = _run_build(config_path, Path(tree["out"]), out, results)
    assert res["rc"] == BD.EXIT_REFUSED
    assert "refusing to run" in res["stdout"] and str(out / "test" / "test.parquet") in res["stdout"]
    assert _snapshot(out, results) == before
    # a fresh --out with the already-recorded test manifest is refused too, and vice versa
    res = _run_build(config_path, Path(tree["out"]), tmp_path / "fresh_out", results)
    assert res["rc"] == BD.EXIT_REFUSED and not (tmp_path / "fresh_out").exists()
    res = _run_build(config_path, Path(tree["out"]), out, tmp_path / "fresh_results")
    assert res["rc"] == BD.EXIT_REFUSED and not (tmp_path / "fresh_results").exists()
    assert _snapshot(out, results) == before
    # the bars files are part of the write-once set: they are listed, and a stray one alone refuses the run
    for name in ("bars_train.parquet", "bars_val.parquet"):
        assert str(out / name) in res["stdout"], name
    lone = tmp_path / "lone_out"
    lone.mkdir()
    (lone / "bars_val.parquet").write_bytes(b"stale")
    res = _run_build(config_path, Path(tree["out"]), lone, tmp_path / "lone_results")
    assert res["rc"] == BD.EXIT_REFUSED and str(lone / "bars_val.parquet") in res["stdout"]
    assert sorted(p.name for p in lone.iterdir()) == ["bars_val.parquet"] and not (tmp_path / "lone_results").exists()


def test_write_once_never_overwrites(tmp_path):
    p = tmp_path / "sub" / "f.bin"
    BD.write_once(p, b"a")
    with pytest.raises(FileExistsError):
        BD.write_once(p, b"b")
    assert p.read_bytes() == b"a"


def test_meta_reports_only_row_counts_for_the_test_split(built):
    meta = built["meta"]
    assert BD.SEALED_SPLITS == ("test",)
    assert set(meta["counts"]["test"]) == {"n_rows", "per_symbol"}
    assert set(meta["per_symbol"][SYMBOL]["counts"]["test"]) == {"n_rows"}
    assert set(meta["outputs"]["test"]) == {"path", "sha256", "n_rows", "bytes"}
    assert {"n_origins", "n_purged", "n_features_ok", "n_nonvoid", "n_zero_label", "n_usable"} <= set(meta["counts"]["train"])
    assert "bars_test" not in meta["outputs"] and set(meta["outputs"]) == {
        "scaler", "train", "val", "test", "test_manifest", "bars_train", "bars_val"}
    test_lines = [ln for ln in built["stdout"].splitlines() if "test" in ln]
    assert test_lines and all("sealed" in ln or ln.startswith("wrote") for ln in test_lines)


# ------------------------------------------------------------------------------------ bars files (audit FIX 1)
CUTOFF = pd.Timestamp(SPLITS["test"][0], tz="UTC")
TRAIN_END = pd.Timestamp(SPLITS["train"][1], tz="UTC") + pd.Timedelta(days=1)


def _independent_x_before(tree: dict, before: str) -> tuple[pd.Series, pd.Series]:
    """(x, missing) on the full grid from the daily zips dated < ``before`` ONLY (evf.data.read_kline_zip)."""
    paths = [p for p in sorted(tree["daily"]) if D.parse_kline_name(Path(p).name)["date"] < before]
    raw = pd.concat([D.read_kline_zip(p) for p in paths], ignore_index=True)
    bar_id = raw["open_time"].dt.as_unit("ns").astype("int64") // D.BAR_NS
    close = pd.Series(raw["close"].to_numpy(), index=bar_id.to_numpy())
    close = close.reindex(np.arange(close.index.min(), close.index.max() + 1))
    return np.log(close).diff() ** 2, close.isna()


def test_bars_close_time_bounds():
    cfg = {"splits": SPLITS}
    assert BD.bars_close_time_bounds(cfg) == {"train": (None, TRAIN_END), "val": (TRAIN_END, CUTOFF)}
    base = BD.bars_close_time_bounds(BASE_CFG)
    assert base == {"train": (None, pd.Timestamp("2023-01-01", tz="UTC")),
                    "val": (pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC"))}
    assert base["val"][1] == S.sealed_cutoff(BASE_CFG)
    # a gap between the end of val and the sealed split belongs to bars_val (it ends AT the cutoff)
    gap = {"splits": {"train": SPLITS["train"], "val": ["2024-12-26", "2024-12-31"], "test": SPLITS["test"]}}
    assert BD.bars_close_time_bounds(gap)["val"] == (TRAIN_END, CUTOFF)
    # without a sealed split the last file ends at its own range end; a train-only config has one file
    no_test = {"splits": {"train": SPLITS["train"], "val": SPLITS["val"]}}
    assert BD.bars_close_time_bounds(no_test)["val"] == (TRAIN_END, CUTOFF)      # val ends the day before test
    assert BD.bars_close_time_bounds({"splits": {"train": SPLITS["train"], "test": SPLITS["test"]}}) == {
        "train": (None, TRAIN_END)}
    with pytest.raises(ValueError):
        BD.bars_close_time_bounds({"splits": {"test": SPLITS["test"]}})


def test_bars_files_follow_the_contract_and_partition_the_pre_cutoff_grid(built, tree):
    columns = list(BD.BARS_COLUMNS)
    assert columns == ["symbol", "bar_id", "open_time", "close_time", "x", "missing", "src_unit"]
    bt, bv = built["bars_train"], built["bars_val"]
    for df in (bt, bv):
        assert list(df.columns) == columns
        assert str(df["bar_id"].dtype) == "int64" and str(df["x"].dtype) == "float64" and df["missing"].dtype == bool
        assert str(df["open_time"].dtype) == "datetime64[ns, UTC]" and str(df["close_time"].dtype) == "datetime64[ns, UTC]"
        assert (df["symbol"] == SYMBOL).all() and (np.diff(df["bar_id"].to_numpy()) == 1).all()
        assert (df["open_time"] == pd.to_datetime(df["bar_id"] * D.BAR_NS, unit="ns", utc=True)).all()
    # bars_train: raw start (warm-up included) .. end of the train split; bars_val: from there .. cutoff
    assert len(bt) == len(_days(FIRST_DAY, SPLITS["train"][1])) * D.BARS_PER_DAY == 10_368
    assert len(bv) == len(_days(SPLITS["val"][0], "2025-01-03")) * D.BARS_PER_DAY == 2_592
    assert bt["open_time"].min() == pd.Timestamp(FIRST_DAY, tz="UTC") and bt["close_time"].max() < TRAIN_END
    assert bv["close_time"].min() >= TRAIN_END and bv["open_time"].min() == TRAIN_END
    assert int(bv["bar_id"].min()) == int(bt["bar_id"].max()) + 1                     # a partition, no overlap, no hole
    assert bv["close_time"].max() < CUTOFF and bv["close_time"].max() >= CUTOFF - BAR    # ends AT the cutoff
    assert int(bv["missing"].sum()) == GAP["n_bars"] and int(bt["missing"].sum()) == 0
    assert set(bt["src_unit"]) == {"ms"} and set(bv["src_unit"]) == {"ms", "us", ""}
    assert (bv.loc[bv["missing"], "src_unit"] == "").all() and np.isnan(bv.loc[bv["missing"], "x"]).all()
    # x is a function of the raw files BEFORE the cutoff only (recomputed independently from those zips)
    x_exp, missing_exp = _independent_x_before(tree, SPLITS["test"][0])
    both = pd.concat([bt, bv], ignore_index=True)
    assert both["bar_id"].to_numpy().tolist() == x_exp.index.tolist()
    got = both["x"].to_numpy()
    assert np.array_equal(np.isnan(got), np.isnan(x_exp.to_numpy()))
    # log(a/b) (build) vs log a - log b (here) differ by cancellation noise of at most ~2|r| |log c| eps ~ 1e-18
    # in absolute terms; atol=1e-16 is ten orders below a typical x (~1e-6), so a filled/bridged/shifted x fails
    assert np.allclose(got[~np.isnan(got)], x_exp.to_numpy()[~np.isnan(got)], rtol=1e-10, atol=1e-16)
    assert np.array_equal(both["missing"].to_numpy(), missing_exp.to_numpy())
    assert int(np.isnan(got).sum()) == 1 + GAP["n_bars"] + 1                           # bar 0, the gap, the bar after
    # the origin rows' labels are sums of exactly these increments (same contract, same file)
    x_by_id = both.set_index("bar_id")["x"]
    rows = pd.concat([built["train"], built["val"]], ignore_index=True)
    k = rows["bar_id"].to_numpy()
    y12 = x_by_id.rolling(STRIDE).sum().reindex(k + STRIDE).to_numpy()      # sum over (k, k+12], NaN if any NaN
    ok = ~rows["void_12"].to_numpy(dtype=bool)
    assert np.allclose(rows.loc[ok, "y_12"].to_numpy(), y12[ok], rtol=1e-10, atol=0)


def test_bars_outputs_are_recorded_and_loadable_only_before_the_seal(built, config_path, monkeypatch):
    meta, out = built["meta"], built["out"]
    assert meta["sealed_cutoff"] == CUTOFF.isoformat() and meta["bars_columns"] == list(BD.BARS_COLUMNS)
    for name, df in (("bars_train", built["bars_train"]), ("bars_val", built["bars_val"])):
        rec = meta["outputs"][name]
        path = out / f"{name}.parquet"
        assert rec["path"] == str(path) and rec["sha256"] == _sha256(path) and rec["bytes"] == path.stat().st_size
        assert rec["n_rows"] == len(df) and rec["per_symbol"] == {SYMBOL: len(df)}
        assert rec["n_missing"] == int(df["missing"].sum())
        assert pq.read_metadata(path).num_rows == len(df)
    assert meta["outputs"]["bars_train"]["close_time_ge"] is None
    assert meta["outputs"]["bars_train"]["close_time_lt"] == TRAIN_END.isoformat()
    assert meta["outputs"]["bars_val"]["close_time_ge"] == TRAIN_END.isoformat()
    assert meta["outputs"]["bars_val"]["close_time_lt"] == CUTOFF.isoformat()
    assert f"wrote bars_train {len(built['bars_train'])} bars" in built["stdout"]
    # the guarded loader accepts both files under the build's config ...
    cfg = yaml.safe_load(config_path.read_text())
    monkeypatch.delenv(S.FINAL_EVAL_ENV, raising=False)
    for name in ("bars_train", "bars_val"):
        loaded = S.load_bars_before_sealed(out / f"{name}.parquet", cfg)
        pd.testing.assert_frame_equal(loaded, built[name])
        assert not S.is_sealed_path(out / f"{name}.parquet")
    # ... and refuses bars_val under a config whose sealed period starts earlier (the file would then leak)
    earlier = copy.deepcopy(cfg)
    earlier["splits"] = {"train": SPLITS["train"], "val": ["2024-12-26", "2024-12-31"], "test": ["2025-01-01", "2025-01-10"]}
    with pytest.raises(PermissionError):
        S.load_bars_before_sealed(out / "bars_val.parquet", earlier)
    assert S.is_sealed_path(out / "test" / "test.parquet")
    with pytest.raises(PermissionError):
        S.assert_not_sealed(out / "test" / "test.parquet")


def test_build_refuses_a_sealed_bars_location(tree, config_path, tmp_path):
    out = tmp_path / "processed" / "test"
    res = _run_build(config_path, Path(tree["out"]), out, tmp_path / "results")
    assert res["rc"] == BD.EXIT_ERROR and "sealed path" in res["stdout"]
    assert not out.exists() and not (tmp_path / "results").exists()


# ------------------------------------------------------------------------------------ usable counts (audit FIX 2)
def _usable_masks(df: pd.DataFrame) -> dict[int, np.ndarray]:
    """usable_H recomputed from the parquet rows: finite features AND non-void AND finite log_y_H."""
    ok = np.isfinite(df[list(FEATURE_COLUMNS)].to_numpy(dtype="float64")).all(axis=1)
    out = {}
    for h in HORIZONS:
        _, void, log_y = label_names(h)
        out[h] = ok & ~df[void].to_numpy(dtype=bool) & np.isfinite(df[log_y].to_numpy(dtype="float64"))
    return out


def test_usable_counts_require_finite_log_labels(built):
    for name in ("train", "val"):
        df, counts = built[name], built["meta"]["counts"][name]
        masks = _usable_masks(df)
        for h in HORIZONS:
            _, void, log_y = label_names(h)
            nonvoid = ~df[void].to_numpy(dtype=bool)
            assert counts["n_nonvoid"][str(h)] == int(nonvoid.sum())
            assert counts["n_zero_label"][str(h)] == int((nonvoid & ~np.isfinite(df[log_y].to_numpy())).sum()) == 0
            assert counts["n_usable"][str(h)] == int(masks[h].sum()) <= counts["n_features_ok"]
        assert built["meta"]["per_symbol"][SYMBOL]["counts"][name]["n_zero_label"] == counts["n_zero_label"]
    assert set(built["meta"]["counts"]["test"]) == {"n_rows", "per_symbol"}        # still row counts only


def _flatten_hour(tree: dict, dst: Path, date: str, hour: int) -> int:
    """Copy the raw tree to ``dst``; in the daily zip of ``date`` set open/high/low/close of the 12 bars of
    clock hour ``hour`` to the close of the bar before, so every return in that hour is exactly zero.
    Returns the bar_id of the hourly origin whose 12-bar label window is that hour."""
    shutil.copytree(tree["out"], dst)
    zpath = dst / SYMBOL / "daily" / f"{SYMBOL}-5m-{date}.zip"
    unit = "us" if date >= US_FROM else "ms"
    with zipfile.ZipFile(zpath) as zf:
        text = zf.read(zf.namelist()[0]).decode()
    scale = SYN.UNIT_SCALE[unit]
    bar = SYN.BAR_MS * scale
    start = SYN.epoch_ms(date) * scale + hour * STRIDE * bar
    ref: str | None = None
    lines = []
    for line in text.split("\n"):
        fields = line.split(",")
        try:
            open_time = int(fields[0])
        except ValueError:                                   # header line (2025-01-01) or trailing empty line
            lines.append(line)
            continue
        if open_time == start - bar:
            ref = fields[4]
        if start <= open_time < start + STRIDE * bar:
            assert ref is not None
            fields[1:5] = [ref] * 4
        lines.append(",".join(fields))
    zpath.unlink()
    SYN.write_kline_zip(zpath, None, unit, csv_bytes="\n".join(lines).encode())
    SYN.write_checksum(zpath)
    return int(pd.Timestamp(f"{date} {hour:02d}:00", tz="UTC").value // D.BAR_NS) - 1


def test_zero_variance_window_is_counted_and_not_usable(tree, config_path, built, tmp_path):
    date, hour = "2024-12-20", 11                            # train, after the 22-day warm-up, no gap nearby
    origin = _flatten_hour(tree, tmp_path / "raw", date, hour)
    assert (origin + 1) % STRIDE == 0
    res = _run_build(config_path, tmp_path / "raw", tmp_path / "out", tmp_path / "results")
    assert res["rc"] == BD.EXIT_OK, res["stdout"]
    meta = json.loads(next((tmp_path / "results" / "build_dataset").glob("*/meta.json")).read_text())
    train = pd.read_parquet(tmp_path / "out" / "train.parquet")
    row = train[train["bar_id"] == origin]
    assert len(row) == 1 and row["split"].item() == "train"
    # the planted origin: label window of zero variance for H=12 only, features all finite, label not void
    assert row["y_12"].item() == 0.0 and np.isneginf(row["log_y_12"].item()) and not row["void_12"].item()
    assert row["y_72"].item() > 0 and row["y_288"].item() > 0
    assert np.isfinite(row[list(FEATURE_COLUMNS)].to_numpy(dtype="float64")).all()
    masks = _usable_masks(train)
    at = (train["bar_id"] == origin).to_numpy()
    assert not masks[12][at].any() and masks[72][at].all() and masks[288][at].all()
    base, got = built["meta"]["counts"]["train"], meta["counts"]["train"]
    assert got["n_zero_label"] == {"12": 1, "72": 0, "288": 0}
    assert meta["counts"]["val"]["n_zero_label"] == {"12": 0, "72": 0, "288": 0}
    assert got["n_rows"] == base["n_rows"] and got["n_nonvoid"] == base["n_nonvoid"]
    assert got["n_features_ok"] == base["n_features_ok"] - 1   # the NEXT origin's rv_1h is 0 -> log_rv_1h NaN
    assert got["n_usable"]["12"] == base["n_usable"]["12"] - 2  # planted origin (label) + next origin (features)
    assert got["n_usable"]["72"] == base["n_usable"]["72"] - 1 and got["n_usable"]["288"] == base["n_usable"]["288"] - 1
    for h in HORIZONS:
        assert got["n_usable"][str(h)] == int(masks[h].sum())
    assert "zero-variance labels {'12': 1, '72': 0, '288': 0}" in res["stdout"]
    # the per-bar series carries the planted zeros as plain increments (x = 0, not NaN, not missing)
    bars = pd.read_parquet(tmp_path / "out" / "bars_train.parquet").set_index("bar_id")
    flat = bars.loc[origin + 1: origin + STRIDE]
    assert len(flat) == STRIDE and (flat["x"] == 0).all() and not flat["missing"].any()


# ------------------------------------------------------------------------------------ scaler
def test_scaler_is_fitted_on_train_rows_only(built):
    scaler, train, val = built["scaler"], built["train"], built["val"]
    scaled = [c for c in FEATURE_COLUMNS if c not in UNSCALED_COLUMNS]
    assert scaler["columns"] == scaled and scaler["unscaled"] == list(UNSCALED_COLUMNS)
    assert scaler["fitted_on"] == "train" and scaler["n_rows"] == len(train) and scaler["ddof"] == 0
    assert scaler["train_sha256"] == built["meta"]["outputs"]["train"]["sha256"]
    for c in scaled:
        col = train[c].astype("float64")
        assert scaler["mean"][c] == pytest.approx(float(col.mean()), rel=1e-12, abs=1e-15)
        assert scaler["std"][c] == pytest.approx(float(col.std(ddof=0)), rel=1e-12, abs=1e-15)
        assert scaler["n_finite"][c] == int(col.notna().sum())
    both = pd.concat([train, val], ignore_index=True)
    assert scaler["mean"]["rv_1h"] != pytest.approx(float(both["rv_1h"].mean()), rel=1e-9)
    assert "hour_of_day" not in scaler["mean"] and "day_of_week" not in scaler["std"]


# ------------------------------------------------------------------------------------ pipeline agreement
def _independent_x(tree: dict) -> pd.Series:
    """Squared log returns on the full bar grid, recomputed from the raw zips with evf.data.read_kline_zip."""
    raw = pd.concat([D.read_kline_zip(p) for p in sorted(tree["daily"])], ignore_index=True)
    bar_id = raw["open_time"].dt.as_unit("ns").astype("int64") // D.BAR_NS
    close = pd.Series(raw["close"].to_numpy(), index=bar_id.to_numpy())
    grid = np.arange(close.index.min(), close.index.max() + 1)
    close = close.reindex(grid)                       # the halt becomes NaN closes
    return np.log(close).diff() ** 2


def test_features_and_labels_agree_with_the_raw_files(built, tree):
    x = _independent_x(tree)
    rv_1h = x.rolling(STRIDE).sum()                   # NaN if any increment in the window is NaN
    rows = pd.concat([built["train"], built["val"]], ignore_index=True)
    expected = rv_1h.reindex(rows["bar_id"].to_numpy()).to_numpy()
    got = rows["rv_1h"].to_numpy()
    assert np.array_equal(np.isnan(expected), np.isnan(got))
    assert np.allclose(got[~np.isnan(got)], expected[~np.isnan(expected)], rtol=1e-10, atol=0)
    # NaN only at the first origin (r undefined at bar 0) and at the first origin after the halt (its
    # window's first increment needs the missing close before it); origins inside the halt are not rows
    assert np.isnan(got).sum() == 2
    # y_12 at origin k is the trailing 1h RV at bar k+12, computed independently
    y12 = rv_1h.reindex(rows["bar_id"].to_numpy() + STRIDE).to_numpy()
    void = rows["void_12"].to_numpy()
    assert np.allclose(rows.loc[~void, "y_12"].to_numpy(), y12[~void], rtol=1e-10, atol=0)
    assert np.isnan(rows.loc[void, "y_12"]).all() and void.sum() == 1   # the origin right before the halt
    # the ms -> us file boundary (2025-01-01) leaves the series continuous
    boundary = rows[rows["close_time"].dt.strftime("%Y-%m-%d") == US_FROM]
    assert len(boundary) == ORIGINS_PER_DAY and np.isfinite(boundary["rv_1h"]).all()
    # clock features are taken at the issue time (slot end), i.e. the hour after the close_time's
    issue = rows["close_time"] + pd.Timedelta(milliseconds=1)
    assert (rows["hour_of_day"].to_numpy() == issue.dt.hour.to_numpy()).all()
    assert (rows["day_of_week"].to_numpy() == issue.dt.dayofweek.to_numpy()).all()


def test_warmup_rows_are_kept_and_counted(built):
    train = built["train"]
    ok = np.isfinite(train[list(FEATURE_COLUMNS)].to_numpy(dtype="float64")).all(axis=1)
    assert built["meta"]["counts"]["train"]["n_features_ok"] == int(ok.sum()) < len(train)
    first_complete = train.loc[ok, "close_time"].min()
    warmup_days = D.BARS_PER_DAY * 22 // D.BARS_PER_DAY                     # 22-day HAR monthly window
    assert first_complete == pd.Timestamp(FIRST_DAY, tz="UTC") + pd.Timedelta(days=warmup_days) - pd.Timedelta(milliseconds=1)


def test_hourly_origins_skip_missing_bars(tree):
    daily = BD.read_zips(BD.find_raw_zips(Path(tree["out"]), SYMBOL, "daily"))
    frame = BD.build_symbol_frame(daily)
    origins = BD.hourly_origins(frame, STRIDE)
    assert ((origins.to_numpy() + 1) % STRIDE == 0).all()
    assert not frame.loc[origins, "missing"].any()
    gap_start = pd.Timestamp(tree["gap"]["start"])
    in_gap = frame.index[(frame["open_time"] >= gap_start) & (frame["open_time"] < pd.Timestamp(tree["gap"]["end_exclusive"]))]
    assert len(in_gap) == GAP["n_bars"] and not origins.isin(in_gap).any()
    assert len(origins) == len(frame) // STRIDE - GAP["n_bars"] // STRIDE


# ------------------------------------------------------------------------------------ QA and provenance
def test_meta_records_qa_crosscheck_and_provenance(built, tree):
    meta = built["meta"]
    sym = meta["per_symbol"][SYMBOL]
    qa = sym["qa"]
    assert qa["n_missing"] == GAP["n_bars"] and qa["n_gaps"] == 1 and qa["unknown_gap_days"] == [GAP["date"]]
    n_ms_days = len([d for d in _days(FIRST_DAY, LAST_DAY) if d < US_FROM])
    assert qa["unit_counts"] == {"ms": n_ms_days * D.BARS_PER_DAY - GAP["n_bars"],
                                 "us": (len(_days(FIRST_DAY, LAST_DAY)) - n_ms_days) * D.BARS_PER_DAY}
    assert qa["n_span_violations"] == 0 and qa["zero_volume_count"] == 0 and qa["ok"] is False
    dvm = sym["daily_vs_monthly"]
    assert dvm["n_monthly_files"] == 1 and dvm["n_disagreeing"] == 1 and dvm["n_monthly_only_bars"] == 0
    assert dvm["disagreement_dates"] == [tree["disagreement"]["open_time"][:10]]
    assert "disagreements" not in dvm                       # no per-bar values in meta
    assert qa["duplicate_counts"]["n_disagreeing"] == 1
    assert sym["raw"]["daily"]["n_files"] == len(tree["daily"]) == len(_days(FIRST_DAY, LAST_DAY))
    assert sym["raw"]["monthly"]["n_files"] == 1
    assert meta["git"] == FAKE_GIT and meta["seed"] == 0 and meta["stochastic"] is False
    assert meta["config"]["splits"] == SPLITS and meta["config_sha256"] == hashlib.sha256(
        Path(meta["config_path"]).read_bytes()).hexdigest()
    assert meta["wall_time_s"] >= 0 and set(meta["environment"]) >= {"python", "numpy", "pandas", "pyarrow"}
    assert meta["known_gap_dates"] == list(BD.KNOWN_GAP_DATES)


def test_monthly_crosscheck(tree):
    raw = Path(tree["out"])
    daily = BD.read_zips(BD.find_raw_zips(raw, SYMBOL, "daily"))
    monthly = BD.read_zips(BD.find_raw_zips(raw, SYMBOL, "monthly"))
    none = BD.monthly_crosscheck(daily, [])
    assert none["n_monthly_files"] == 0 and none["n_duplicate_bar_ids"] == 0 and none["disagreements"] == []
    cc = BD.monthly_crosscheck(daily, monthly)
    n_dec = len([d for d in _days(FIRST_DAY, LAST_DAY) if d.startswith("2024-12")])
    assert cc["n_duplicate_bar_ids"] == n_dec * D.BARS_PER_DAY - GAP["n_bars"]
    assert cc["n_disagreeing"] == 1
    rec = cc["disagreements"][0]
    assert pd.Timestamp(rec["open_time"]) == pd.Timestamp(tree["disagreement"]["open_time"])
    assert rec["column"] in D.NUMERIC_COLUMNS and rec["kept_file"].endswith("2024-12-30.zip")
    assert rec["dropped_file"] == Path(tree["disagreement"]["file"]).name
    assert set(rec) == {"bar_id", "open_time", "kept_file", "dropped_file", "column"}


def test_calendar_maxima_match_the_proposal():
    per_symbol = BD.calendar_max_origins(BASE_CFG["splits"], STRIDE)
    assert per_symbol == {"train": 26_304, "val": 8_760, "test": 17_544}
    n_symbols = len(BASE_CFG["assets"])
    assert {s: n * n_symbols for s, n in per_symbol.items()} == {"train": 52_608, "val": 17_520, "test": 35_088}
    with pytest.raises(ValueError):
        BD.calendar_max_origins(BASE_CFG["splits"], 0)


def test_known_gap_dates_match_data_notes_section_6():
    text = (ROOT / "docs" / "data_notes.md").read_text()
    section = text.split("## 6.", 1)[1].split("\n## ", 1)[0]
    dates = re.findall(r"^\|\s*(\d{4}-\d{2}-\d{2})\s*\|", section, flags=re.MULTILINE)
    assert len(dates) == 15 and tuple(dates) == BD.KNOWN_GAP_DATES


def test_missing_symbol_is_an_error_and_writes_nothing(tree, config_path, tmp_path):
    res = _run_build(config_path, Path(tree["out"]), tmp_path / "out", tmp_path / "results", "--symbols", "ETHUSDT")
    assert res["rc"] == BD.EXIT_ERROR and "no daily zips" in res["stdout"]
    assert not (tmp_path / "out").exists() and not (tmp_path / "results").exists()


def test_cli_defaults():
    args = BD.build_parser().parse_args([])
    assert Path(args.config) == ROOT / "configs" / "base.yaml"
    assert Path(args.raw) == ROOT / "data" / "raw" and Path(args.out) == ROOT / "data" / "processed"
    assert Path(args.results) == ROOT / "results" and args.seed == 0 and args.symbols is None
    assert BD.build_parser().parse_args(["--symbols", "BTCUSDT", "ETHUSDT"]).symbols == ["BTCUSDT", "ETHUSDT"]


# ------------------------------------------------------------------------------------ data report
@pytest.fixture(scope="module")
def report(tree, config_path, tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("report")
    md = base / "docs" / "data_report.md"
    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BD, "git_info", lambda cwd=None: dict(FAKE_GIT))
        rc = DR.run(DR.build_parser().parse_args(["--config", str(config_path), "--raw", tree["out"],
                                                  "--report", str(md), "--results", str(base / "results")]), out=buf)
    assert rc == 0, buf.getvalue()
    run_dir = next((base / "results" / "data_report").glob("*"))
    return {"md": md, "text": md.read_text(), "run_dir": run_dir, "stdout": buf.getvalue(),
            "meta": json.loads((run_dir / "meta.json").read_text())}


def test_report_covers_raw_qa(report, tree):
    text = report["text"]
    assert text.startswith("# Data report") and f"## {SYMBOL}" in text
    assert "| unknown gap days | 2024-12-31 |" in text
    assert "| 2024-12-31T02:00:00+00:00 | 2024-12-31T03:55:00+00:00 | 24 | 2024-12-31 | no |" in text
    assert "| daily-vs-monthly disagreeing bars | 1 (dates: 2024-12-30) |" in text
    assert "| timestamp units (present rows) | ms: 12072, us: 2880 |" in text
    assert "| 2024-12 | 8928 | 8904 | 24 | 0 |" in text                     # bars per month
    assert text.count("| outside range |") == len(BD.KNOWN_GAP_DATES)        # known-halt cross-check table
    assert (report["run_dir"] / f"qa_{SYMBOL}.json").is_file()
    qa = json.loads((report["run_dir"] / f"qa_{SYMBOL}.json").read_text())
    assert qa["n_missing"] == GAP["n_bars"] and qa["daily_vs_monthly"]["n_disagreeing"] == 1
    assert (report["run_dir"] / "data_report.md").read_text() == text


def test_report_usable_counts_and_labels_are_train_val_only(report, built):
    text = report["text"]
    usable = text.split("## Usable counts")[1].split("## Label distribution")[0]
    labels = text.split("## Label distribution")[1]
    assert "(train and val only)" in usable and "| test |" not in usable and "| test |" not in labels
    counts = built["meta"]["counts"]
    assert f"| {SYMBOL} | train | 864 | 864 | 24 | {counts['train']['n_rows']} | {counts['train']['n_features_ok']} |" in usable
    assert f"| {SYMBOL} | val | 216 | 214 | 24 | {counts['val']['n_rows']} | {counts['val']['n_features_ok']} |" in usable
    table = pd.read_parquet(report["run_dir"] / "usable_counts.parquet")
    assert set(table["split"]) == {"train", "val"} and set(table["symbol"]) == {SYMBOL, DR.POOLED_LABEL}
    label_table = pd.read_parquet(report["run_dir"] / "label_summary.parquet")
    assert set(label_table["split"]) == {"train", "val"} and set(label_table["horizon_bars"]) == set(HORIZONS)
    assert report["meta"]["sealed_cutoff"] == "2025-01-04T00:00:00+00:00"
    assert report["meta"]["reported_splits"] == ["train", "val"]
    assert DR.REPORT_SPLITS == ("train", "val")


def test_report_truncates_the_frame_before_the_sealed_split(tree, config_path):
    cfg = yaml.safe_load(config_path.read_text())
    cutoff = DR.sealed_cutoff(cfg["splits"])
    assert cutoff == pd.Timestamp(SPLITS["test"][0], tz="UTC")
    frame = BD.build_symbol_frame(BD.read_zips(BD.find_raw_zips(Path(tree["out"]), SYMBOL, "daily")))
    trunc = DR.truncate_before(frame, cutoff)
    assert len(trunc) == (len(_days(FIRST_DAY, LAST_DAY)) - _n_days("test")) * D.BARS_PER_DAY
    assert trunc["open_time"].max() < cutoff and trunc.attrs["dedup"] == frame.attrs["dedup"]
    assert DR.truncate_before(frame, None) is frame
    assert DR.sealed_cutoff({"train": SPLITS["train"], "val": SPLITS["val"]}) is None


def test_report_cli_defaults():
    args = DR.build_parser().parse_args([])
    assert Path(args.report) == ROOT / "docs" / "data_report.md" and Path(args.raw) == ROOT / "data" / "raw"
    assert Path(args.results) == ROOT / "results" and args.symbols is None
