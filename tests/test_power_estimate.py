"""Tests for scripts/power_estimate.py: the sealed-path refusal (CLAUDE.md rule 1), the one-sided (primary)
and two-sided MDD, the x-only mode on a synthetic bars parquet (methods review M3) and the report structure."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "sim_study.yaml"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PE = _load("power_estimate", ROOT / "scripts" / "power_estimate.py")
R = PE.R
M = PE.M
BPD = 288                      # 5-minute bars
MD = 30                        # protocol median window (days)
ALPHA_H = 0.05 / 12            # Holm first step over the 12 primary tests
POWER = 0.8


# ----------------------------------------------------------------------------------- sealed guard
@pytest.mark.parametrize("path", ["data/processed/test/test.parquet", "/abs/x/processed/TEST/bars.parquet",
                                  "data/processed/test"])
def test_refuse_sealed_path_raises_without_the_override(path, monkeypatch):
    monkeypatch.delenv("EVF_FINAL_EVAL", raising=False)
    with pytest.raises(PermissionError):
        PE.refuse_sealed_path(path)
    for bad in ("0", "true", ""):
        with pytest.raises(PermissionError):
            PE.refuse_sealed_path(path, environ={"EVF_FINAL_EVAL": bad})
    assert PE.refuse_sealed_path(path, environ={"EVF_FINAL_EVAL": "1"}) == Path(path)
    monkeypatch.setenv("EVF_FINAL_EVAL", "1")
    assert PE.refuse_sealed_path(path) == Path(path)


def test_refuse_sealed_path_passes_validation_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("EVF_FINAL_EVAL", raising=False)
    for ok in ("data/processed/bars_val.parquet", "data/processed/bars_train.parquet",
               tmp_path / "bars_val_synthetic.parquet"):
        assert PE.refuse_sealed_path(ok) == Path(ok)


def test_main_refuses_a_sealed_bars_path_before_writing_anything(tmp_path, monkeypatch):
    monkeypatch.delenv("EVF_FINAL_EVAL", raising=False)
    sealed = tmp_path / "processed" / "test" / "bars.parquet"
    out = tmp_path / "res"
    with pytest.raises(PermissionError):
        PE.main(["--config", str(CONFIG), "--x", str(sealed), "--out", str(out)])
    assert not out.exists()


# ------------------------------------------------------------------------------------ MDD algebra
def test_mdd_one_sided_is_primary_and_smaller_than_two_sided():
    sd, n = 3.0, 40
    one = PE.mdd(sd, n, ALPHA_H, POWER, two_sided=False)
    two = PE.mdd(sd, n, ALPHA_H, POWER)                       # default two-sided: backward compatible
    assert one["normal"] == pytest.approx((stats.norm.ppf(1 - ALPHA_H) + stats.norm.ppf(POWER)) * sd / math.sqrt(n))
    assert two["normal"] == pytest.approx((stats.norm.ppf(1 - ALPHA_H / 2) + stats.norm.ppf(POWER)) * sd / math.sqrt(n))
    assert one["t"] == pytest.approx((stats.t.ppf(1 - ALPHA_H, n - 1) + stats.t.ppf(POWER, n - 1)) * sd / math.sqrt(n))
    assert one["normal"] < two["normal"] and one["t"] < two["t"] and one["t"] > one["normal"]
    both = PE.mdd_both(sd, n, ALPHA_H, POWER)
    assert both["primary"] == "one_sided" and both["n"] == n
    assert both["one_sided"] == one and both["two_sided"] == two
    per = PE.mdd_per_sigma(n, ALPHA_H, POWER)
    assert per["one_sided"] * sd == pytest.approx(one["normal"]) and per["two_sided"] * sd == pytest.approx(two["normal"])
    assert all(math.isnan(v) for v in PE.mdd(sd, 1, ALPHA_H, POWER).values())
    assert all(math.isnan(v) for v in PE.mdd_per_sigma(1, ALPHA_H, POWER).values())


# ---------------------------------------------------------------------------------- synthetic bars
def _synthetic_bars(n_days: int, bursts: list[int], nan_days=(), symbol: str = "SYN") -> pd.DataFrame:
    """A constant series (x = 1e-6) with one-day x10 bursts starting at the given days, on the 5-minute grid
    with the columns of scripts/build_dataset.py's bars files; optional NaN (missing) bars at `nan_days`."""
    n = n_days * BPD
    x = np.full(n, 1e-6)
    for d in bursts:
        x[d * BPD:(d + 1) * BPD] = 1e-5
    missing = np.zeros(n, dtype=bool)
    for d in nan_days:
        x[d * BPD] = np.nan
        missing[d * BPD] = True
    close = pd.date_range("2023-01-01 00:04:59.999", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({"symbol": symbol, "bar_id": np.arange(n, dtype=np.int64), "open_time": close - pd.Timedelta(minutes=5),
                         "close_time": close, "x": x, "missing": missing, "src_unit": "ms"})


BURSTS = [45, 75, 105]


@pytest.fixture(scope="module")
def bars_path(tmp_path_factory) -> Path:
    a = _synthetic_bars(120, BURSTS, symbol="AAA")
    b = _synthetic_bars(120, BURSTS, nan_days=[60], symbol="BBB")   # one NaN bar blinds the detector for 32 days
    p = tmp_path_factory.mktemp("bars") / "bars_val_synthetic.parquet"
    pd.concat([b, a], ignore_index=True).to_parquet(p, index=False)   # symbols deliberately unsorted
    return p


def test_detector_warmup_and_blind_mask():
    assert PE.detector_warmup_bars(BPD, MD) == (MD + 2) * BPD - 1
    x = np.ones(50 * BPD)
    assert not PE.detector_blind_mask(x, BPD, MD).any()
    x[10 * BPD] = np.nan
    blind = PE.detector_blind_mask(x, BPD, MD)
    span = (MD + 2) * BPD - 1                                     # ~32 days, inside the 50-day series
    assert blind[10 * BPD] and blind[10 * BPD + span - 1] and not blind[10 * BPD - 1] and not blind[10 * BPD + span]
    assert blind.sum() == span


def test_x_only_mode_counts_protocol_events_on_synthetic_bars(bars_path):
    cfg = R.load_study_config(CONFIG, quick=True)
    counts, events, info = PE.x_only_mode(bars_path, cfg)
    cdf = pd.DataFrame(counts)
    assert set(cdf["symbol"]) == {"AAA", "BBB"} and sorted(set(cdf["k_mult"])) == [2.0, 3.0]
    # x = 1 baseline, x10 for one day from bar b: rv[k] = 288 + 9 (k - b + 1) crosses k_mult x 288 at
    # k - b = 32 (k_mult 2) and 64 (k_mult 3); a one-day burst does not move the 30-day median: no 'down'
    for k, off in ((2.0, 32), (3.0, 64)):
        ev_a = events[(events["symbol"] == "AAA") & (events["k_mult"] == k)]
        assert list(ev_a["kind"]) == ["up"] * 3 and list(ev_a["bar"]) == [d * BPD + off for d in BURSTS]
        ca = cdf[(cdf["symbol"] == "AAA") & (cdf["k_mult"] == k)].iloc[0]
        assert ca["n_up_events"] == 3 and ca["n_down_events"] == 0 and ca["n_up_events_full_window"] == 3
        ev_b = events[(events["symbol"] == "BBB") & (events["k_mult"] == k)]
        assert list(ev_b["bar"]) == [d * BPD + off for d in (45, 105)]   # the burst at day 75 falls in the blind span
        assert cdf[(cdf["symbol"] == "BBB") & (cdf["k_mult"] == k)].iloc[0]["n_up_events"] == 2
    close_times = pd.to_datetime(events["close_time"])
    assert (close_times.dt.tz is not None) and len(events) == 2 * (3 + 2)
    warm = info["detector_warmup_bars"]
    assert warm == (MD + 2) * BPD - 1 and info["detector_warmup_days"] == pytest.approx(warm / BPD)
    sa, sb = info["symbols"]["AAA"], info["symbols"]["BBB"]
    assert sa["n_x_nan"] == 0 and sa["n_missing"] == 0 and sb["n_x_nan"] == 1 and sb["n_missing"] == 1
    assert sa["frac_detector_blind_after_warmup"] == 0.0
    assert sb["frac_detector_blind_after_warmup"] == pytest.approx(((MD + 2) * BPD - 1) / (120 * BPD - warm))
    assert sa["effective_years"] == pytest.approx((120 * BPD - warm) / (365 * BPD))
    assert cdf["per_year"].iloc[0] == pytest.approx(cdf["n_up_events"].iloc[0] / cdf["effective_years"].iloc[0])


def test_read_bars_rejects_irregular_grid_and_missing_columns(tmp_path):
    good = _synthetic_bars(2, [], symbol="AAA")
    p_cols = tmp_path / "bars_no_missing.parquet"
    good.drop(columns=["missing"]).to_parquet(p_cols, index=False)
    with pytest.raises(KeyError):
        PE.read_bars(p_cols, 5.0)
    holes = good.drop(index=[10, 11]).reset_index(drop=True)
    p_holes = tmp_path / "bars_holes.parquet"
    holes.to_parquet(p_holes, index=False)
    with pytest.raises(ValueError):
        PE.read_bars(p_holes, 5.0)
    p_ok = tmp_path / "bars_ok.parquet"
    good.drop(columns=["symbol"]).to_parquet(p_ok, index=False)
    series = PE.read_bars(p_ok, 5.0)
    assert list(series) == ["ALL"] and len(series["ALL"]) == 2 * BPD
    assert list(series["ALL"].columns) == ["close_time", "x", "missing"]


def test_x_only_main_writes_report_with_validation_counts_and_simulated_sigma(bars_path, tmp_path, monkeypatch):
    monkeypatch.delenv("EVF_FINAL_EVAL", raising=False)
    sigma_json = tmp_path / "power.json"
    sigma_json.write_text(json.dumps({"run_id": "power_sim_test", "cells": [
        {"k_mult": 2.0, "horizon": 72, "K": 5, "level": 0.9, "sigma_d": 3.0, "mean_d": -2.0},
        {"k_mult": 3.0, "horizon": 72, "K": 5, "level": 0.9, "sigma_d": 4.0, "mean_d": -2.5},
        {"k_mult": 9.0, "horizon": 72, "K": 5, "level": 0.9, "sigma_d": 1.0, "mean_d": 0.0}]}))   # k not in the config: ignored
    out = tmp_path / "res"
    rc = PE.main(["--config", str(CONFIG), "--x", str(bars_path), "--out", str(out), "--sigma-from", str(sigma_json)])
    assert rc == 0
    run = next(out.glob("power_xonly_*"))
    rep = json.loads((run / "power.json").read_text())
    assert rep["mode"] == "x_only" and rep["event_count_source"] == "validation_bars"
    assert rep["primary_sidedness"] == "one_sided" and rep["sigma_d_source"] == "simulation:power_sim_test"
    assert rep["run_id"] == run.name and rep["alpha_holm_first_step"] == pytest.approx(ALPHA_H)
    assert rep["z_sum"]["one_sided"] < rep["z_sum"]["two_sided"]
    e2 = rep["events"]["k=2"]
    assert e2["n_up_events_pooled"] == 5 and e2["n_down_events_pooled"] == 0
    assert e2["per_symbol"]["AAA"]["n_up_events"] == 3 and e2["per_symbol"]["BBB"]["n_up_events"] == 2
    assert e2["ci_suppressed"] is False and rep["events"]["k=3"]["n_up_events_pooled"] == 5
    assert e2["mdd_over_sigma_d"]["one_sided"] == pytest.approx((stats.norm.ppf(1 - ALPHA_H) + stats.norm.ppf(POWER)) / math.sqrt(5))
    cells = {c["k_mult"]: c for c in rep["cells"]}
    assert set(cells) == {2.0, 3.0}
    c2 = cells[2.0]
    assert c2["n_events"] == 5 and c2["sigma_d"] == 3.0 and c2["mdd_at_n_validation"]["primary"] == "one_sided"
    assert c2["mdd_at_n_validation"]["one_sided"]["normal"] == pytest.approx(3.0 * e2["mdd_over_sigma_d"]["one_sided"])
    assert c2["mdd_at_n_validation"]["two_sided"]["normal"] == pytest.approx(3.0 * e2["mdd_over_sigma_d"]["two_sided"])
    meta = json.loads((run / "meta.json").read_text())
    assert meta["mode"] == "x_only" and meta["x_sha256"] == PE.file_sha256(bars_path) and meta["sigma_from"] == str(sigma_json)
    assert meta["profiling"]["n_panels"] == 0 and len(meta["profiling"]["detector_seconds"]) == 4
    assert meta["config"]["power"]["k_mult"] == [2.0, 3.0]
    assert (run / "events.csv").exists() and not (run / "per_event.csv").exists()
    ev = pd.read_csv(run / "events.csv")
    assert list(ev.columns) == ["k_mult", "symbol", "kind", "bar", "close_time", "ratio", "rv", "ref"] and len(ev) == 10
    # without --sigma-from: counts only, no cells
    out2 = tmp_path / "res2"
    assert PE.main(["--config", str(CONFIG), "--x", str(bars_path), "--out", str(out2)]) == 0
    rep2 = json.loads((next(out2.glob("power_xonly_*")) / "power.json").read_text())
    assert rep2["cells"] == [] and rep2["sigma_d_source"] is None and rep2["events"]["k=2"]["n_up_events_pooled"] == 5


# --------------------------------------------------------------------------------- report (sim mode)
def test_power_report_simulation_structure_one_sided_primary():
    cfg = R.load_study_config(CONFIG, quick=True)
    counts = [{"k_mult": 2.0, "seed": 0, "n_up_events": 10, "years": 2.0, "per_year": 5.0, "n_dgp_bursts": 4}]
    d = np.random.default_rng(0).normal(-1.0, 2.0, 10)
    diffs = [{"k_mult": 2.0, "horizon": 72, "K": 5, "level": 0.9, "seed": 0, "event": i, "bar": 1000 * i,
              "excess_ours": float(v) - 1.0, "excess_ref": -1.0, "d": float(v)} for i, v in enumerate(d)]
    rep = PE.power_report(counts, diffs, cfg)
    assert rep["primary_sidedness"] == "one_sided" and rep["sigma_d_source"] == "simulation"
    assert rep["event_count_source"].startswith("dgp_calendar")
    assert rep["events_per_2y"]["k=2"]["mean_per_2y"] == pytest.approx(10.0)
    c = rep["cells"][0]
    sd = float(np.std(d, ddof=1))
    assert c["sigma_d"] == pytest.approx(sd) and c["mean_d"] == pytest.approx(float(d.mean())) and c["n_events_total"] == 10
    one = PE.mdd(sd, 10, ALPHA_H, POWER, two_sided=False)
    assert c["mdd_at_n_per_2y"]["one_sided"] == one and c["mdd_at_n_per_2y"]["primary"] == "one_sided"
    assert c["mdd_at_n_per_2y"]["two_sided"]["normal"] > c["mdd_at_n_per_2y"]["one_sided"]["normal"]
    assert c["mdd_over_sigma_d"]["one_sided"] * sd == pytest.approx(one["normal"])


def test_profiling_summary_simulation():
    prof = [{"seed": 0, "horizon": 72, "level": 0.9, "n_origins": 100, "n_eval": 90, "build_seconds": 4.0,
             "n_runs": 2, "calibrator_seconds_ours": 0.5, "calibrator_seconds_ref": 0.3, "calibrator_seconds_per_run": 0.4},
            {"seed": 0, "horizon": 288, "level": 0.9, "n_origins": 100, "n_eval": 90, "build_seconds": 6.0,
             "n_runs": 2, "calibrator_seconds_ours": 0.7, "calibrator_seconds_ref": 0.1, "calibrator_seconds_per_run": 0.4}]
    s = PE.profiling_summary(prof, 12.0)
    assert s["n_panels"] == 2 and s["calibrator_runs"] == 4 and s["calibrator_seconds_per_run_mean"] == pytest.approx(0.4)
    assert s["calibrator_seconds_per_run_max"] == 0.7 and s["panel_build_seconds_mean"] == 5.0 and s["elapsed_seconds"] == 12.0
    assert PE.profiling_summary([], 1.0)["n_panels"] == 0


# ------------------------------------------------------------------ near / calm strata (simulation mode)
def test_near_scheduled_event_and_power_report_strata_leave_pooled_values_unchanged():
    bars = np.array([99, 100, 400, 401, 1000, 1300, 1301])
    near = PE.near_scheduled_event(bars, [1000, 100], 300)         # starts need not be sorted; the window is closed
    assert list(near) == [False, True, True, False, True, True, False]
    assert not PE.near_scheduled_event(bars, [], 300).any() and PE.near_scheduled_event([], [100], 300).shape == (0,)
    strata = PE.stratified_d([-4.0, -2.0, 0.0, 1.0, 5.0], [True, True, False, False, False])
    assert strata == {"mean_d_near": -3.0, "sigma_d_near": pytest.approx(math.sqrt(2.0)), "n_near": 2,
                      "mean_d_calm": 2.0, "sigma_d_calm": pytest.approx(math.sqrt(7.0)), "n_calm": 3}
    one = PE.stratified_d([1.0, 2.0], [True, False])               # single-event strata: mean defined, sigma_d NaN
    assert one["mean_d_near"] == 1.0 and math.isnan(one["sigma_d_near"]) and one["n_calm"] == 1
    assert math.isnan(PE.stratified_d([1.0, 2.0], [True, True])["mean_d_calm"])

    cfg = R.load_study_config(CONFIG, quick=True)
    counts = [{"k_mult": 2.0, "seed": 0, "n_up_events": 10, "years": 2.0, "per_year": 5.0, "n_dgp_bursts": 4}]
    d = np.random.default_rng(1).normal(-1.0, 2.0, 10)
    is_near = np.array([True, True, True, False, False, False, False, False, False, False])
    base = [{"k_mult": 2.0, "horizon": 72, "K": 5, "level": 0.9, "seed": 0, "event": i, "bar": 1000 * i,
             "excess_ours": float(v) - 1.0, "excess_ref": -1.0, "d": float(v)} for i, v in enumerate(d)]
    with_near = [{**row, "near": bool(f)} for row, f in zip(base, is_near)]
    plain, strat = PE.power_report(counts, base, cfg), PE.power_report(counts, with_near, cfg)
    c0, c1 = plain["cells"][0], strat["cells"][0]
    assert not any(k in c0 for k in ("mean_d_near", "n_calm")) and "strata" not in plain      # no near flag -> no strata keys
    assert {k: c1[k] for k in c0} == c0                                                     # pooled values untouched
    assert c1["n_near"] == 3 and c1["n_calm"] == 7 and c1["n_near"] + c1["n_calm"] == c1["n_events_total"]
    assert c1["mean_d_near"] == pytest.approx(float(d[:3].mean())) and c1["sigma_d_near"] == pytest.approx(float(np.std(d[:3], ddof=1)))
    assert c1["mean_d_calm"] == pytest.approx(float(d[3:].mean())) and c1["sigma_d_calm"] == pytest.approx(float(np.std(d[3:], ddof=1)))
    assert c1["sigma_d"] == pytest.approx(float(np.std(d, ddof=1))) and strat["strata"]["near_days"] == PE.NEAR_DAYS == 4.0


# ------------------------------------------------------- read_bars: the grid is defined by bar_id, not close_time
def test_read_bars_accepts_early_closed_halt_bars_and_rejects_bar_id_gaps(tmp_path):
    bars = _synthetic_bars(2, [], symbol="AAA")
    early = bars.copy()
    early.loc[100, "close_time"] = early.loc[100, "close_time"] - pd.Timedelta(minutes=2)    # halt: closed 2 min before its slot end
    p_early = tmp_path / "bars_early_close.parquet"
    early.sample(frac=1.0, random_state=0).to_parquet(p_early, index=False)                  # unsorted input: sorted by bar_id on read
    series = PE.read_bars(p_early, 5.0)                                                     # must not raise
    assert list(series) == ["AAA"] and len(series["AAA"]) == len(bars) == 2 * BPD
    got = series["AAA"]["close_time"].reset_index(drop=True)
    assert got[100] == early.loc[100, "close_time"] and got[100] < got[99] + pd.Timedelta(minutes=5)   # early close kept as is
    assert (got.diff().dropna().iloc[:98] == pd.Timedelta(minutes=5)).all()
    assert np.array_equal(series["AAA"]["x"].to_numpy(), bars["x"].to_numpy())               # row order = bar_id order
    # without bar_id the grid falls back to open_time, which is regular even for the early-closed bar
    p_open = tmp_path / "bars_early_close_no_bar_id.parquet"
    early.drop(columns=["bar_id"]).to_parquet(p_open, index=False)
    assert len(PE.read_bars(p_open, 5.0)["AAA"]) == 2 * BPD
    # a gap in bar_id (bars 10 and 11 absent) is an irregular grid even when the other bars are fine
    gap = early.drop(index=[10, 11]).reset_index(drop=True)
    p_gap = tmp_path / "bars_bar_id_gap.parquet"
    gap.to_parquet(p_gap, index=False)
    with pytest.raises(ValueError, match="bar_id"):
        PE.read_bars(p_gap, 5.0)
