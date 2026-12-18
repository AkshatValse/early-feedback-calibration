"""Tests for src/evf/sealed.py: the sealed test-set guard (CLAUDE.md rule 1).

Covers the path predicate on representative paths, the PermissionError and the EVF_FINAL_EVAL override,
the cutoff derivation, and the cutoff check of load_bars_before_sealed on tiny parquets written to
tmp_path. Nothing under the repository's data/ or results/ is touched.
"""
from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from evf import sealed as S

ROOT = Path(__file__).resolve().parents[1]
BASE_CFG = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
CFG = {"splits": {"train": ["2024-11-20", "2024-12-25"], "val": ["2024-12-26", "2025-01-03"],
                  "test": ["2025-01-04", "2025-01-10"]}}
CUTOFF = pd.Timestamp("2025-01-04", tz="UTC")
BAR = pd.Timedelta(minutes=5)
MS = pd.Timedelta(milliseconds=1)


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv(S.FINAL_EVAL_ENV, raising=False)


# ------------------------------------------------------------------------------------ path predicate
@pytest.mark.parametrize("path,expected", [
    # the sealed sub-directory under processed
    ("data/processed/test/test.parquet", True),
    ("data/processed/test", True),
    ("data/processed/test/", True),
    ("/abs/anywhere/data/processed/test/predictions.parquet", True),
    ("data/processed/sub/test/x.parquet", True),             # nested below processed still counts
    ("DATA/Processed/TEST/x.parquet", True),                 # case-insensitive (macOS file systems are)
    # the file-name rule
    ("data/processed/test.parquet", True),
    ("results/test_manifest.json", False),   # metadata outside data/processed is not sealed
    ("anything/test-preds.csv", False),      # name rule applies only under a processed/ directory
    ("data/processed/test-preds.csv", True),
    # not sealed
    ("data/processed/train.parquet", False),
    ("data/processed/val.parquet", False),
    ("data/processed/bars_train.parquet", False),
    ("data/processed/bars_val.parquet", False),
    ("data/processed/scaler.json", False),
    ("data/raw/BTCUSDT/daily/BTCUSDT-5m-2024-01-01.zip", False),
    ("data/test/x.parquet", False),                          # 'test' not under a processed directory
    ("some/test/processed/x.parquet", False),                # 'test' before processed, not under it
    ("data/processed/testing/x.parquet", False),             # component must equal 'test'
    ("data/processed/latest.parquet", False),                # name must START with 'test'
    ("results/build_dataset/run/meta.json", False),
])
def test_is_sealed_path(path, expected, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                              # relative paths resolve under a neutral cwd
    assert S.is_sealed_path(path) is expected
    assert S.is_sealed_path(Path(path)) is expected          # PathLike accepted
    if path.startswith("/"):
        return
    assert S.is_sealed_path(tmp_path / path) is expected     # absolute form agrees


def test_is_sealed_path_sees_through_a_symlink_and_a_sealed_cwd(tmp_path, monkeypatch):
    sealed_dir = tmp_path / "data" / "processed" / "test"
    sealed_dir.mkdir(parents=True)
    (sealed_dir / "preds.parquet").write_bytes(b"x")
    link = tmp_path / "harmless.parquet"
    link.symlink_to(sealed_dir / "preds.parquet")
    assert S.is_sealed_path(link)                            # resolved form is sealed
    monkeypatch.chdir(sealed_dir)
    assert S.is_sealed_path("preds.parquet")                 # relative path inside the sealed directory
    assert S.SEALED_SUBDIR == "test"


# ------------------------------------------------------------------------------------ assertion and override
def test_assert_not_sealed_raises_permission_error_unless_overridden(monkeypatch):
    sealed = "data/processed/test/test.parquet"
    with pytest.raises(PermissionError, match="sealed"):
        S.assert_not_sealed(sealed)
    with pytest.raises(S.SealedDataError):
        S.assert_not_sealed(Path(sealed))
    assert S.assert_not_sealed("data/processed/bars_val.parquet") is None
    assert S.assert_not_sealed("data/processed/train.parquet") is None
    for wrong in ("0", "true", "yes", "", " 1"):             # only the exact string "1" lifts the seal
        monkeypatch.setenv(S.FINAL_EVAL_ENV, wrong)
        assert not S.final_eval_enabled()
        with pytest.raises(PermissionError):
            S.assert_not_sealed(sealed)
    monkeypatch.setenv(S.FINAL_EVAL_ENV, "1")
    assert S.final_eval_enabled()
    assert S.assert_not_sealed(sealed) is None
    assert S.FINAL_EVAL_ENV == "EVF_FINAL_EVAL"
    assert S.final_eval_enabled({"EVF_FINAL_EVAL": "1"}) and not S.final_eval_enabled({})


# ------------------------------------------------------------------------------------ cutoff
def test_sealed_cutoff():
    assert S.sealed_cutoff(BASE_CFG) == pd.Timestamp("2024-01-01", tz="UTC")
    assert S.sealed_cutoff(CFG) == CUTOFF and S.sealed_cutoff(CFG).tzinfo is not None
    assert S.sealed_cutoff({"splits": {"test": [dt.date(2025, 1, 4), dt.date(2025, 1, 10)]}}) == CUTOFF
    assert S.sealed_cutoff({"splits": {"test": ["2025-01-04T00:00:00+00:00", "x"]}}) == CUTOFF
    assert S.sealed_cutoff({"splits": {"test": ["2025-01-04 02:00+02:00", "x"]}}) == CUTOFF   # converted to UTC
    with pytest.raises(KeyError):
        S.sealed_cutoff({"splits": {"train": CFG["splits"]["train"], "val": CFG["splits"]["val"]}})
    with pytest.raises(KeyError):
        S.sealed_cutoff({})
    with pytest.raises(ValueError):
        S.sealed_cutoff({"splits": {"test": ["2025-01-04 12:00", "x"]}})


# ------------------------------------------------------------------------------------ bars loader
def _bars(close_times: list[pd.Timestamp]) -> pd.DataFrame:
    n = len(close_times)
    close = pd.DatetimeIndex(close_times).as_unit("ns")
    open_time = close - (BAR - MS)
    return pd.DataFrame({
        "symbol": "BTCUSDT", "bar_id": (open_time.asi8 // BAR.value).astype("int64"),
        "open_time": open_time, "close_time": close, "x": np.arange(n, dtype="float64") * 1e-7,
        "missing": [False] * n, "src_unit": ["ms"] * n,
    })


def _write(path: Path, df: pd.DataFrame) -> Path:
    df.to_parquet(path, index=False)
    return path


def test_load_bars_before_sealed_accepts_rows_before_the_cutoff(tmp_path):
    close = [CUTOFF - 3 * BAR - MS, CUTOFF - 2 * BAR - MS, CUTOFF - BAR - MS, CUTOFF - MS]   # last bar ends AT the cutoff
    path = _write(tmp_path / "bars_val.parquet", _bars(close))
    got = S.load_bars_before_sealed(path, CFG)
    pd.testing.assert_frame_equal(got, pd.read_parquet(path))
    assert len(got) == 4 and got["close_time"].max() == CUTOFF - MS
    assert S.load_bars_before_sealed(str(path), CFG).shape == (4, 7)       # str path accepted


@pytest.mark.parametrize("bad", [CUTOFF, CUTOFF + BAR - MS, CUTOFF + pd.Timedelta(days=30)], ids=["at", "first_bar", "later"])
def test_load_bars_before_sealed_raises_on_a_row_at_or_after_the_cutoff(tmp_path, monkeypatch, bad):
    close = [CUTOFF - 2 * BAR - MS, CUTOFF - BAR - MS, bad]
    path = _write(tmp_path / "bars_val.parquet", _bars(close))
    with pytest.raises(PermissionError, match="sealed cutoff 2025-01-04"):
        S.load_bars_before_sealed(path, CFG)
    with pytest.raises(S.SealedDataError):
        S.load_bars_before_sealed(path, CFG)
    # the override (final evaluation only) reads the same file unchanged
    monkeypatch.setenv(S.FINAL_EVAL_ENV, "1")
    assert len(S.load_bars_before_sealed(path, CFG)) == 3


def test_load_bars_before_sealed_depends_on_the_config_cutoff(tmp_path):
    close = [CUTOFF - BAR - MS, CUTOFF - MS]
    path = _write(tmp_path / "bars_val.parquet", _bars(close))
    assert len(S.load_bars_before_sealed(path, CFG)) == 2
    earlier = copy.deepcopy(CFG)
    earlier["splits"]["test"] = ["2025-01-03", "2025-01-10"]
    with pytest.raises(PermissionError):
        S.load_bars_before_sealed(path, earlier)
    with pytest.raises(KeyError):                                            # no test split: cutoff undefined
        S.load_bars_before_sealed(path, {"splits": {"train": CFG["splits"]["train"]}})


def test_load_bars_before_sealed_refuses_a_sealed_path_before_reading(tmp_path, monkeypatch):
    sealed_dir = tmp_path / "processed" / "test"
    sealed_dir.mkdir(parents=True)
    path = _write(sealed_dir / "bars.parquet", _bars([CUTOFF - MS]))        # content itself is fine
    calls = []
    monkeypatch.setattr(S.pd, "read_parquet", lambda *a, **k: calls.append(a) or pd.DataFrame())
    with pytest.raises(PermissionError):
        S.load_bars_before_sealed(path, CFG)
    assert calls == []                                                       # refused before any read
    with pytest.raises(PermissionError):
        S.load_bars_before_sealed(tmp_path / "processed" / "test_bars.parquet", CFG)  # name rule under processed/, file need not exist
    assert calls == []


def test_load_bars_before_sealed_validates_the_close_time_column(tmp_path):
    df = _bars([CUTOFF - MS])
    with pytest.raises(KeyError):
        S.load_bars_before_sealed(_write(tmp_path / "a.parquet", df.drop(columns="close_time")), CFG)
    with pytest.raises(TypeError):
        S.load_bars_before_sealed(_write(tmp_path / "b.parquet", df.assign(close_time=[1])), CFG)
    naive = df.assign(close_time=df["close_time"].dt.tz_localize(None))   # naive timestamps are taken as UTC
    assert len(S.load_bars_before_sealed(_write(tmp_path / "c.parquet", naive), CFG)) == 1
    naive_bad = df.assign(close_time=(df["close_time"] + MS).dt.tz_localize(None))
    with pytest.raises(PermissionError):
        S.load_bars_before_sealed(_write(tmp_path / "d.parquet", naive_bad), CFG)
