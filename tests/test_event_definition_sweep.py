"""Tests for scripts/event_definition_sweep.py: parity of the local detector with evf.metrics.shift_events,
the persistence rule, the RV-window numerator, the scoring against the DGP calendar and an end-to-end quick run."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ES = _load("event_definition_sweep", ROOT / "scripts" / "event_definition_sweep.py")
M = ES.M


# ------------------------------------------------------------------------------------ detector
def _noisy_series(n_days: int, bpd: int, seed: int, nan_bar: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_t(3, n_days * bpd) ** 2 * 1e-6
    for d in (12, 20, 29):                                  # a few multi-hour bursts
        x[d * bpd: d * bpd + 3 * bpd // 4] *= 8.0
    if nan_bar is not None:
        x[nan_bar] = np.nan
    return x


@pytest.mark.parametrize("nan_bar", [None, 15 * 24])
def test_local_detector_with_persistence_one_equals_shift_events(nan_bar):
    bpd, md, stride, sep = 24, 5, 3, 36
    x = _noisy_series(40, bpd, seed=1, nan_bar=nan_bar)
    ratio = ES.ratio_series(x, bpd, bpd, md)
    total = 0
    for k in (1.5, 2.0, 3.0):
        ref = M.shift_events(x, bpd, k, median_days=md, min_separation=sep)
        ref = ref.loc[ref["kind"] == "up", "bar"].to_numpy()
        total += len(ref)
        assert np.array_equal(ES.persistent_up_events(ratio, k, 1, stride, sep), ref)
    assert total >= 5                                       # the comparison is not vacuous


def test_persistence_confirms_at_later_hourly_origins_and_declares_there():
    n, stride = 100, 4
    r = np.ones(n)
    r[10:30] = 3.0                                          # sustained run: crossing at 10
    r[50:53] = 3.0                                          # 3-bar blip: crossing at 50, back below before 54
    r[60:80] = 3.0                                          # sustained run: crossing at 60
    r[n - 2:] = 3.0                                         # crossing at 98; the confirmation bars lie past the end
    f = ES.persistent_up_events
    assert list(f(r, 2.0, 1, stride, 1)) == [10, 50, 60, 98]
    assert list(f(r, 2.0, 2, stride, 1)) == [14, 64]        # blip fails at 54; 98 + 4 is out of range
    assert list(f(r, 2.0, 3, stride, 1)) == [18, 68]
    assert list(f(r, 2.0, 1, stride, 20)) == [10, 50, 98]   # 60 is only 10 bars after 50: dropped (greedy)
    r2 = r.copy()
    r2[14] = np.nan                                         # NaN is not 'above'
    assert list(f(r2, 2.0, 3, stride, 1)) == [68]
    with pytest.raises(ValueError):
        f(r, 2.0, 0, stride, 1)


def test_rv_window_is_the_numerator_and_the_reference_uses_the_same_window():
    bpd, md = 24, 5                                         # hourly bars: 6h = 6 bars
    x = np.ones(20 * bpd)
    b = 12 * bpd
    x[b:b + bpd] = 10.0                                     # one-day x10 burst
    for hours, expected in ((24, b + 2), (6, b)):           # 24h RV: 24 + 9 m > 2 x 24 at m = 3; 6h RV: 6 + 9 m > 2 x 6 at m = 1
        rb = ES.Definition(2.0, 1, hours).rv_bars(bpd)
        ratio = ES.ratio_series(x, rb, bpd, md)
        assert list(ES.persistent_up_events(ratio, 2.0, 1, 3, 1)) == [expected]
        assert ratio[b - 1] == pytest.approx(1.0)           # reference = median of the same-window series
    with pytest.raises(ValueError):
        ES.Definition(2.0, 1, 6).rv_bars(10)                # 6h is not a whole number of 10-bars-per-day bars


def test_definition_grid():
    defs = ES.all_definitions()
    assert len(defs) == 18 and len({d.name for d in defs}) == 18
    assert {d.rv_bars(288) for d in defs} == {72, 288}
    assert [d.name for d in defs if d.is_current_rule] == ["k2_p1_rv24h", "k3_p1_rv24h", "k4_p1_rv24h"]


# -------------------------------------------------------------------------------------- scoring
def test_score_events_precision_recall_and_lag():
    starts, window, bph = [1000, 5000], 1152, 12.0
    declared = [900, 1010, 1100, 3000, 5200]                # 900: before a start (false); 1010 / 1100 share a window
    s = ES.score_events(declared, starts, 0, window, bph)
    assert s["n_events"] == 5 and s["n_true"] == 3 and s["precision"] == pytest.approx(0.6)
    assert s["recall"] == 1.0 and s["n_detected"] == 2 and s["n_windows_multi"] == 1
    lags = [10 / 12, 200 / 12]
    assert s["lag_median_h"] == pytest.approx(np.median(lags)) and s["lag_p90_h"] == pytest.approx(np.percentile(lags, 90))
    s2 = ES.score_events(declared, starts, 2000, window, bph)       # the first start precedes the warm-up: not in the recall denominator
    assert s2["n_scheduled_evaluable"] == 1 and s2["recall"] == 1.0 and s2["n_true"] == 3
    s3 = ES.score_events([1000 + window + 1], starts, 0, window, bph)   # one bar outside the window
    assert s3["n_true"] == 0 and s3["recall"] == 0.0 and np.isnan(s3["lag_median_h"])
    s4 = ES.score_events([], starts, 0, window, bph)
    assert np.isnan(s4["precision"]) and s4["recall"] == 0.0 and s4["n_events"] == 0
    s5 = ES.score_events([5, 10], [], 0, window, bph)               # nothing scheduled: all false, recall undefined
    assert s5["precision"] == 0.0 and np.isnan(s5["recall"])


# ------------------------------------------------------------------ forward-looking (evaluation-only) variants
def test_forward_definitions_and_labels():
    fd = ES.forward_definitions()
    assert [d.name for d in fd] == ["fwd6h_k2", "fwd6h_k3", "fwd6h_k4", "fwd24h_k2", "fwd24h_k3", "fwd24h_k4",
                                    "fwd6h_ref24_k2", "fwd6h_ref24_k3", "fwd6h_ref24_k4"]
    assert [d.back_bars(288) for d in fd[:7:3]] == [72, 288, 72] and fd[6].ref_bars(288) == 288 and fd[6].rv_bars(288) == 72
    assert fd[0].ratio_keys(288) == (("fwd", 72, 72), ("trail", 288)) and fd[6].ratio_keys(288) == (("fwd", 72, 288), ("trail", 288))
    assert ES.all_definitions()[0].back_bars(288) == 0 and len(ES.all_definitions()) == 18      # the ex-post grid is unchanged
    assert len(ES.sweep_definitions()) == 27 and not any(d.is_current_rule for d in fd)
    assert fd[0].window_label == "fwd 6h" and fd[6].window_label == "fwd 6h (24h ref)" and fd[0].persistence_label == "-"
    with pytest.raises(ValueError):
        ES.Definition(2.0, 1, 6, kind="bogus")


def test_forward_ratio_looks_ahead_and_the_reference_window_sets_the_scale():
    bpd, md = 24, 5                                         # hourly bars
    x = np.ones(20 * bpd)
    b = 12 * bpd
    x[b:b + bpd] = 10.0                                     # one-day x10 burst
    f6 = ES.forward_ratio(x, 6, 6, bpd, md)
    assert f6[b - 7] == pytest.approx(1.0)                  # bars b-6 .. b-1: calm
    assert f6[b - 6] == pytest.approx(15.0 / 6.0)           # bars b-5 .. b: the first burst bar is already inside the forward window
    assert np.isnan(f6[-6:]).all() and not np.isnan(f6[-7])    # the forward window runs past the series end
    lit = ES.forward_ratio(x, 6, 24, bpd, md)               # 6h forward RV over the 24h-window median: calm ratio 1/4
    assert lit[b - 7] == pytest.approx(6.0 / 24.0) and lit[b - 1] == pytest.approx(60.0 / 24.0)
    assert np.isnan(ES.forward_ratio(x, 6, 6, bpd, md, start=b)[:b]).all()
    trail = ES.ratio_series(x, bpd, bpd, md)
    f24 = ES.forward_ratio(x, 24, 24, bpd, md)
    # 6h: (6 + 9 m) / 6 > 2 from m = 1, i.e. k = b - 6; 24h: (24 + 9 m) / 24 > 2 from m = 3, i.e. k = b - 22
    assert list(ES.forward_up_events(f6, trail, 2.0, 36)) == [b - 6]
    assert list(ES.forward_up_events(f24, trail, 2.0, 36)) == [b - 22]
    # the trailing ratio passes 2 at b + 2 (m = 3): candidates are b - 22 .. b + 1 only
    assert list(ES.forward_up_events(f24, trail, 2.0, 1)) == list(range(b - 22, b + 2))
    assert list(ES.forward_up_events(lit, trail, 2.0, 36)) == [b - 2]       # literal reading: (6 + 9 m) / 24 > 2 needs m >= 5 of the 6 forward bars in the burst


def test_forward_up_events_condition_nan_and_separation():
    f = np.array([np.nan, 3, 3, 3, 3, 3, 1, 3, 3, np.nan, 3], dtype=float)
    t = np.array([1, 1, 3, 1, 1, 1, 1, 1, 1, 1, np.nan], dtype=float)
    assert list(ES.forward_up_events(f, t, 2.0, 1)) == [1, 3, 4, 5, 7, 8]    # trailing > k, NaN either side, forward <= k excluded
    assert list(ES.forward_up_events(f, t, 2.0, 3)) == [1, 4, 7]             # greedy, earliest kept
    assert list(ES.thin_events([5, 6, 9, 20], 4)) == [5, 9, 20]


def test_score_events_forward_window_negative_lags_and_window_hit():
    starts, ends, window, bph = [1000, 5000], [1500, 5000], 1152, 12.0
    declared = [850, 900, 1010, 4200, 7000]
    s = ES.score_events(declared, starts, 0, window, bph, back_bars=100, ends=ends, post_bars=864)
    # true iff -100 <= d - s <= 1152: 900 and 1010 only (850 is 150 early, 4200 is 800 early, 7000 is 2000 late)
    assert s["n_true"] == 2 and s["precision"] == pytest.approx(0.4)
    assert s["n_detected"] == 1 and s["recall"] == 0.5                       # start 5000 has no declared event in [4900, 6152]
    assert s["lag_p10_h"] == s["lag_median_h"] == s["lag_p90_h"] == pytest.approx(-100 / 12) and s["detections"] == [(1000, -100 / 12)]
    # window hit: a scheduled start in [d, d + 864): 850, 900, 4200 (not 1010: the onset is already behind it, nor 7000)
    assert s["n_window_hit"] == 3 and s["window_hit_rate"] == pytest.approx(0.6)
    # overlap with a burst [start, end]: also 1010 (burst 1000..1500 still on), not 7000
    assert s["n_window_overlap"] == 4 and s["window_overlap_rate"] == pytest.approx(0.8)
    ex = ES.score_events(declared, starts, 0, window, bph)                     # defaults: ex-post window, no hit scoring
    assert ex["n_true"] == 1 and ex["n_window_hit"] == 0 and ex["n_window_overlap"] == 0       # back_bars=0: only 1010 is true


def test_wilson_interval_and_event_clusters():
    lo, hi = ES.wilson(30, 39)                              # 0.77 pooled
    assert 0.60 < lo < 0.64 and 0.86 < hi < 0.90
    assert ES.wilson(0, 10)[0] == 0.0 and ES.wilson(10, 10)[1] == pytest.approx(1.0) and np.isnan(ES.wilson(0, 0)[0])
    # BTC / ETH events of one shift coincide: three groups when chained within 864 bars
    assert ES.event_clusters([100, 150, 900, 2000, 2700, 9000], 864) == 3
    assert ES.event_clusters([], 864) == 0 and ES.event_clusters([5], 864) == 1


# ----------------------------------------------------------------------------------- end to end
def _bars_file(path: Path, n_days: int = 50, bpd: int = 288) -> Path:
    frames = []
    for sym, seed in (("AAA", 0), ("BBB", 1)):
        n = n_days * bpd
        rng = np.random.default_rng(seed)
        x = rng.standard_t(4, n) ** 2 * 1e-6
        x[40 * bpd: 40 * bpd + bpd] *= 6.0
        missing = np.zeros(n, dtype=bool)
        missing[3000] = True
        x[3000] = np.nan
        close = pd.date_range("2023-01-01 00:04:59.999", periods=n, freq="5min", tz="UTC")
        close_arr = close.to_series().reset_index(drop=True)
        close_arr.iloc[5000] -= pd.Timedelta(minutes=2)                 # early-closed (halt) bar: still a regular slot
        frames.append(pd.DataFrame({"symbol": sym, "bar_id": 5_575_104 + np.arange(n, dtype=np.int64),
                                    "open_time": close - pd.Timedelta(minutes=5), "close_time": close_arr.to_numpy(),
                                    "x": x, "missing": missing}))
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False)
    return path


def test_main_quick_end_to_end_and_sealed_path_refusal(tmp_path, monkeypatch):
    monkeypatch.delenv("EVF_FINAL_EVAL", raising=False)
    bars = _bars_file(tmp_path / "bars_val_synthetic.parquet")
    out, doc = tmp_path / "res", tmp_path / "doc.md"
    rc = ES.main(["--quick", "--n-days", "60", "--dgps", "step_up", "none", "--bars", str(bars), "--out", str(out),
                  "--docs", str(doc), "--seed", "3"])
    assert rc == 0
    run = next(out.glob("event_sweep_*_seed3_quick"))
    sim = pd.read_csv(run / "sweep.csv")
    assert len(sim) == 27 * 2 and set(sim["dgp"]) == {"step_up", "none"} and set(sim["seed"]) == {3}
    for col in ("definition", "kind", "events_per_year", "precision", "recall", "lag_p10_h", "lag_median_h", "lag_p90_h",
                "window_hit_rate", "n_events", "n_true"):
        assert col in sim.columns
    assert set(sim["kind"]) == {"expost", "fwd"} and sim.loc[sim["kind"] == "fwd", "definition"].nunique() == 9
    assert (run / "lags.csv").exists() and list(pd.read_csv(run / "lags.csv").columns[:3]) == ["definition", "start_bar", "lag_h"]
    none = sim[sim["dgp"] == "none"]
    assert none["recall"].isna().all() and (none["n_scheduled"] == 0).all()
    assert (none["window_hit_rate"].dropna() == 0).all()                       # nothing scheduled: no post-window can contain a start
    val = pd.read_csv(run / "validation.csv")
    assert len(val) == 27 * 2 and set(val["symbol"]) == {"AAA", "BBB"}
    assert (val["n_bars"] == 50 * 288).all()                            # the early-closed bar did not break the grid
    summ = pd.read_csv(run / "summary.csv")
    sv = summ[summ["dgp"] == "validation"]
    assert len(sv) == 27 and (sv["n_symbols"] == 2).all() and (sv["n_clusters_total"] <= sv["n_events_total"]).all()
    assert np.allclose(sv["events_per_calendar_year"], sv["events_per_year_mean"] * 2)
    meta = json.loads((run / "meta.json").read_text())
    assert meta["seed"] == 3 and meta["seeds"] == [3] and "git_sha" in meta and meta["config"]["power"]["median_days"] == 30
    assert meta["validation"]["bars_sha256"] == ES.PE.file_sha256(bars) and meta["window_bars"] == 1152
    text = doc.read_text()
    assert "1152 bars" in text and "Window hit rate" in text and "Table C" in text and "Forward-label criterion" in text and "Table A" in text and "k4_p1_rv24h" not in text.split("**Criterion**")[0]
    assert (run / "summary.csv").exists() and (run / "sweep.md").read_text() == text
    assert ES.main(["--quick", "--n-days", "60", "--dgps", "none", "--no-validation", "--out", str(tmp_path / "res2"),
                    "--docs", str(doc)]) == 0                           # an existing docs file is not overwritten
    assert doc.read_text() == text
    sealed = tmp_path / "processed" / "test" / "bars.parquet"
    out3 = tmp_path / "res3"
    with pytest.raises(PermissionError):
        ES.main(["--quick", "--bars", str(sealed), "--out", str(out3)])
    assert not out3.exists()
