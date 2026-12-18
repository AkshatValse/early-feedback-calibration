"""Tests for src/evf/real_runner.py and scripts/run_calibrators.py on a synthetic bars + base-prediction fixture.

Covered: event order (bars before the issue, early credit before the next issue) and causality; warm-start
continuity (train rows of a full run equal a train-only run; the first val bound continues the train state);
void handling at a planted gap and the tail of the series; the K = 0 twin identities and the sanity twin at K = 5;
`outcome_table` reproducing the calibrator's bookkeeping bit for bit; the AcMCP matrix layout against
`evf.acmcp.cv_matrices`, the column-subset trackers against the plain port, causality of the baselines' offsets;
D5 with the run-length bootstrap against `evf.metrics`; the forward event label against
scripts/event_definition_sweep.py; the equal-budget configuration check and the grids against the Phase 2 configs;
an end-to-end panel and a tiny run of the script; and static guards: nothing under data/processed/test is read.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evf.metrics as M
import evf.real_runner as RR
import evf.sim_runner as R
from evf import acmcp as AC
from evf import bases as B
from evf.calibration import EarlyFeedbackCalibrator, pending_count, run_series
from evf.features import FEATURE_COLUMNS
from evf.sealed import SealedDataError

CONFIG = ROOT / "configs" / "run_calibrators.yaml"
BAR_MIN = 288 * 18231                       # 2019-12-01 00:00 UTC, a multiple of 288 so that origins are hour ends
HORIZONS_ALL = (12, 24, 36, 48, 60, 72, 288)


# ============================================================================================ fixtures
def _rolling(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=w).sum().to_numpy()


def synth_series(n_bars: int, seed: int, burst: tuple[int, int] | None = None, gaps: Sequence = ()) -> np.ndarray:
    """Squared returns with a slowly varying variance, an optional x6 burst and NaN gap bars (missing bar + next)."""
    rng = np.random.default_rng(seed)
    lv = np.zeros(n_bars)
    for i in range(1, n_bars):
        lv[i] = 0.995 * lv[i - 1] + 0.05 * rng.standard_normal()
    s2 = 1e-6 * np.exp(lv)
    if burst is not None:
        s2[burst[0]: burst[1]] *= 6.0
    x = s2 * rng.standard_normal(n_bars) ** 2
    for g in gaps:
        x[g] = np.nan
        x[g + 1] = np.nan
    return x


from collections.abc import Sequence  # noqa: E402


def make_table(symbol: str, x: np.ndarray, n_train: int, horizons: Sequence[int], warm_days: int = 5) -> pd.DataFrame:
    """Origin table in the processed schema: hourly origins, the 14 features (finite after a warm-up and where the
    windows hold no NaN), the labels y_H / void_H / log_y_H for H in `horizons`, the split."""
    n = x.size
    pos = np.arange(11, n, 12)
    big = max(horizons)
    train = pos[pos + big <= n_train - 1]
    val = pos[(pos >= n_train) & (pos + big <= n - 1)]
    pos = np.concatenate([train, val])
    rv = {w: _rolling(x, w) for w in (12, 72, 288, 2016)}
    feats = {"rv_1h": rv[12][pos], "rv_6h": rv[72][pos], "rv_24h": rv[288][pos], "rv_7d": rv[2016][pos]}
    feats["har_d"] = feats["rv_24h"]
    feats["har_w"] = feats["rv_7d"] / 5.0
    feats["har_m"] = feats["rv_7d"] / 5.0
    feats["ret_1h"] = np.sqrt(feats["rv_1h"])
    feats["absret_1h"] = np.sqrt(feats["rv_1h"])
    feats["logvol_1h"] = np.zeros(pos.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        feats["log_rv_1h"] = np.log(feats["rv_1h"])
    bid = BAR_MIN + pos
    close = pd.to_datetime((bid * 300 + 300), unit="s", utc=True) - pd.Timedelta(milliseconds=1)
    feats["hour_of_day"] = close.round("h").hour.to_numpy()
    feats["day_of_week"] = close.dayofweek.to_numpy()
    feats["n_missing_lookback_7d"] = np.zeros(pos.size, dtype=np.int64)
    df = pd.DataFrame({"symbol": symbol, "bar_id": bid, "close_time": close, **feats})
    nan_warm = pos < warm_days * 288
    for c in ("rv_1h", "rv_6h", "rv_24h", "rv_7d", "har_d", "har_w", "har_m", "ret_1h", "absret_1h", "log_rv_1h"):
        df.loc[nan_warm, c] = np.nan
    cs = np.concatenate([[0.0], np.nancumsum(x)])
    cn = np.concatenate([[0], np.cumsum(np.isnan(x))])
    for H in horizons:
        hi = np.minimum(pos + H + 1, n)
        void = (cn[hi] - cn[pos + 1]) > 0
        y = np.where(void, np.nan, cs[hi] - cs[pos + 1])
        df[f"y_{H}"] = y
        df[f"void_{H}"] = void
        with np.errstate(divide="ignore", invalid="ignore"):
            df[f"log_y_{H}"] = np.log(y)
    df["split"] = np.where(pos < n_train, "train", "val")
    return df


def make_bars(symbol: str, x: np.ndarray, n_train: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    pos = np.arange(x.size)
    bid = BAR_MIN + pos
    ot = pd.to_datetime(bid * 300, unit="s", utc=True)
    df = pd.DataFrame({"symbol": symbol, "bar_id": bid, "open_time": ot,
                       "close_time": ot + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1), "x": x,
                       "missing": np.isnan(x), "src_unit": "ms"})
    return df.iloc[:n_train].reset_index(drop=True), df.iloc[n_train:].reset_index(drop=True)


def make_preds(table: pd.DataFrame, horizons: Sequence[int], levels: Sequence[float], model: str, seed: int,
               mult: float, drop_frac: float = 0.0) -> pd.DataFrame:
    """A crude base: log(mult x H x rv_24h / 288) shifted per level; NaN where features are NaN."""
    rows = []
    rng = np.random.default_rng(seed + 5)
    for H in horizons:
        for lvl in levels:
            b = np.log(mult * H * table["rv_24h"].to_numpy() / 288.0) + (0.35 if lvl > 0.92 else 0.0)
            f = pd.DataFrame({"symbol": table["symbol"].to_numpy(), "bar_id": table["bar_id"].to_numpy(),
                              "close_time": table["close_time"].to_numpy(), "horizon": H, "level": float(lvl),
                              "model": model, "seed": seed, "b": b, "split": table["split"].to_numpy()})
            if drop_frac:
                f = f[rng.random(len(f)) >= drop_frac]
            rows.append(f)
    out = pd.concat(rows, ignore_index=True)
    out["horizon"] = out["horizon"].astype("int64")
    out["seed"] = out["seed"].astype("int64")
    out["bar_id"] = out["bar_id"].astype("int64")
    return out[list(B.CONTRACT_COLUMNS)]


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    """Two-symbol-free synthetic dataset: 30 train days + 24 val days of 5-minute bars with a burst in val and gaps
    in train and val; qhar-like and ewma-like base predictions at horizons 12, 24, ..., 72, 288."""
    root = tmp_path_factory.mktemp("synth")
    n_train, n_val = 30 * 288, 24 * 288
    n = n_train + n_val
    gaps = [10 * 288 + 40, n_train + 17 * 288 + 100, n_train + 21 * 288 + 7]   # after the burst: a gap NaNs the detector's reference for days
    x = synth_series(n, seed=3, burst=(n_train + 9 * 288, n_train + 10 * 288 + 150), gaps=gaps)
    table = make_table("AAAUSDT", x, n_train, (12, 72, 288))
    bt, bv = make_bars("AAAUSDT", x, n_train)
    data_dir = root / "processed"
    data_dir.mkdir()
    table[table["split"] == "train"].to_parquet(data_dir / "train.parquet")
    table[table["split"] == "val"].to_parquet(data_dir / "val.parquet")
    bt.to_parquet(data_dir / "bars_train.parquet")
    bv.to_parquet(data_dir / "bars_val.parquet")
    base_cfg = {"splits": {"train": ["2019-12-01", "2019-12-30"], "val": ["2019-12-31", "2020-01-30"],
                           "test": ["2030-01-01", "2030-12-31"]}}
    (root / "base.yaml").write_text(yaml.safe_dump(base_cfg))
    preds_q = make_preds(table, HORIZONS_ALL, (0.9, 0.95), "qhar", 0, 2.0)
    preds_e = make_preds(table, (12, 72, 288), (0.9, 0.95), "ewma", 0, 3.0)
    pq_path, pe_path = root / "qhar.parquet", root / "ewma.parquet"
    preds_q.to_parquet(pq_path)
    preds_e.to_parquet(pe_path)
    return {"root": root, "data_dir": data_dir, "base_config": root / "base.yaml", "x": x, "table": table,
            "n_train": n_train, "n": n, "gaps": gaps, "preds_q": preds_q, "preds_e": preds_e, "pq": pq_path,
            "pe": pe_path}


def small_cfg(**over) -> dict:
    cfg = RR.load_config(CONFIG, quick=True)
    cfg["symbols"], cfg["horizons"], cfg["levels"] = ["AAAUSDT"], [12, 72], [0.9]
    cfg.pop("quick_limits", None)
    cfg["events"].update({"median_days": 4, "expost_k": [2, 3], "forward_k": [4, 3]})
    cfg["metrics"]["bootstrap"].update({"n_boot": 100, "block": 24})
    cfg["metrics"]["recover"].update({"max_origins": 200})
    cfg["baselines"].update({"ncal": 24, "rolling": True, "scorecast": "off"})
    cfg["calibrators"] = {"arms": R.DEFAULT_GRID["arms"], "eta": [0.02], "window_offset": [6], "kappa": [2.0],
                          "tau": [0.0], "deadband": ["hard"], "cmax": 0.5, "soft_at_tau0": False}
    cfg["bakeoff"] = {"budget": 1, "families": R.DEFAULT_BAKEOFF["families"], "restrict": {"tau": [0.0], "deadband": ["hard"]},
                      "eta_none": [0.02], "coverage_tol": 0.05, "event_set": "fwd24h_k4"}
    cfg["baselines"].update({"budget": 1, "acmcp": {"lr": [0.1], "ki_scale": [1.0]}, "mpi": {"lr": [0.1], "ki_scale": [1.0]},
                             "macp": {"gamma": [0.005]}})
    cfg["store"] = {"forecasts": "all", "splits": ["val"], "headline": {}, "headline_baselines": {}}
    for k, v in over.items():
        cfg[k] = v
    return cfg


@pytest.fixture(scope="module")
def loaded(synth):
    data = RR.load_real_data(synth["data_dir"], synth["base_config"], ["AAAUSDT"], (12, 72, 288))
    runs = RR.load_base_runs([synth["pq"], synth["pe"]])
    return data, runs


def spec(integ="when_known", corr="gated", eta=0.02, early=True, off=6, kappa=2.0) -> R.CalibratorSpec:
    return R.CalibratorSpec(integ, corr, eta, early, off if corr != "none" else 0, kappa if corr != "none" else 1.0)


# ============================================================================== configuration and grids
def test_default_grid_equals_phase2_main_config_and_full_profile_equals_sim_study():
    cfg = RR.load_config(CONFIG)
    main = R.load_study_config(ROOT / "configs" / "sim_study_main.yaml")
    assert RR.calibrator_specs(cfg) == R.calibrator_grid(R.bakeoff_grid(main))
    assert cfg["bakeoff"]["budget"] == main["bakeoff"]["budget"] == 6
    assert cfg["bakeoff"]["restrict"] == main["bakeoff"]["restrict"]
    full = RR.load_config(CONFIG, profile="full")
    sim = R.load_study_config(ROOT / "configs" / "sim_study.yaml")
    assert RR.calibrator_specs(full) == R.calibrator_grid(R.bakeoff_grid(sim))
    assert full["bakeoff"]["budget"] == sim["bakeoff"]["budget"] == 12
    assert full["bakeoff"]["eta_none"] == sim["bakeoff"]["eta_none"]


def test_equal_budget_per_family_calibrators_and_baselines_in_every_profile():
    for profile in (None, "full"):
        cfg = RR.load_config(CONFIG, profile=profile)
        sizes = RR.validate_config(cfg)
        assert sizes.pop("base") == 1                       # the raw base bound has no free parameter: not budgeted
        assert set(sizes.values()) == {int(cfg["bakeoff"]["budget"])}
        assert {"acmcp", "mpi", "macp", "rolling"} <= set(sizes)
    q = RR.load_config(CONFIG, quick=True)
    assert set(RR.validate_config(q).values()) == {1}


def test_validate_config_rejects_unequal_budgets():
    cfg = RR.load_config(CONFIG)
    bad = json.loads(json.dumps(cfg))
    bad["baselines"]["macp"]["gamma"] = bad["baselines"]["macp"]["gamma"][:-1]
    with pytest.raises(ValueError, match="baseline budget"):
        RR.validate_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["bakeoff"]["eta_none"] = bad["bakeoff"]["eta_none"][:-1]
    with pytest.raises(ValueError, match="bake-off budget"):
        RR.validate_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["baselines"]["budget"] = 7
    with pytest.raises(ValueError, match="baselines.budget"):
        RR.validate_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["baselines"]["reference_eta"] = 0.123
    with pytest.raises(ValueError, match="reference_eta"):
        RR.validate_config(bad)


def test_quick_config_is_one_symbol_h72_level90_eta002_two_arms_plus_twins():
    q = RR.load_config(CONFIG, quick=True)
    assert q["symbols"] == ["BTCUSDT"] and q["horizons"] == [72] and q["levels"] == [0.90]
    specs = RR.calibrator_specs(q)
    assert {s.arm for s in specs} == {"delayed/none", "when_known/none[off]", "when_known/gated", "when_known/gated[off]"}
    assert all(s.eta == 0.02 and (not s.has_window or s.window_offset == 24) for s in specs)
    assert q["quick_limits"]["max_val_origins"] == 2000


# ======================================================================================== event order
def _panel(loaded, H=72, level=0.9, model="qhar", cfg=None):
    data, runs = loaded
    return RR.build_panel(data, runs, "AAAUSDT", H, level, model, 0, cfg or small_cfg(), {}, None)


def test_bars_before_issue_and_early_credit_reaches_the_next_issue(synth, loaded):
    """H = 12: the forecast issued at origin o resolves at bar o + 12 = the next origin; the bar is observed BEFORE
    the issue, so the next bound already carries the credit. H = 72: a miss confirmed one bar after the issue is
    credited by `when_known` at the next origin (12 bars later) but not by `delayed` (not resolved yet)."""
    data, runs = loaded
    alpha, eta = 0.1, 0.02
    # every other bound is huge (all cover, one cover credit -eta*alpha resolves between consecutive origins); the
    # planted one is tiny (certain miss, confirmed at its first bar)
    for H, integ, expect in ((12, "delayed", eta * (1 - alpha)),                    # resolves at the next origin
                             (72, "when_known", eta * (1 - alpha) - eta * alpha),    # credited at bar o + 1
                             (72, "delayed", -eta * alpha)):                         # still pending at the next origin
        preds = runs.preds.copy()
        sel = (preds["model"] == "qhar") & (preds["horizon"] == H) & np.isclose(preds["level"], 0.9)
        first_val = data.tables["AAAUSDT"].query("split == 'val'").bar_id.iloc[10]
        preds.loc[sel, "b"] = 30.0
        preds.loc[sel & (preds["bar_id"] == first_val), "b"] = -60.0          # a bound no bar sum can stay under
        panel = RR.build_panel(data, RR.BaseRuns(preds, runs.sources, runs.keys), "AAAUSDT", H, 0.9, "qhar", 0,
                               small_cfg(), {}, None)
        rr = RR.run_calibrator_cell(panel, spec(integ, "none", 0.02))
        fc = rr.fc.set_index("bar_id")
        nxt = first_val + 12
        theta_next = float(fc.loc[nxt, "theta"])
        theta_at = float(fc.loc[first_val, "theta"])
        assert fc.loc[first_val, "err"] == 1.0
        assert theta_next - theta_at == pytest.approx(expect, abs=1e-12), (H, integ)
        # the bound issued at `nxt` is base + theta (no correction): it saw the credit, never the bars after it
        assert float(fc.loc[nxt, "log_upper"]) == pytest.approx(float(fc.loc[nxt, "base_log_upper"]) + theta_next)


def test_bounds_depend_on_bars_up_to_the_origin_only(synth, loaded):
    panel = _panel(loaded)
    s = spec("when_known", "gated")
    base = RR.run_calibrator_cell(panel, s).fc["log_upper"].to_numpy()
    cut_i = len(panel.origins) // 2
    cut = int(panel.origins[cut_i])
    panel2 = RR.build_panel(*loaded, "AAAUSDT", 72, 0.9, "qhar", 0, small_cfg(), {}, None)
    rng = np.random.default_rng(1)
    x2 = panel2.x.copy()
    x2[cut + 1:] = np.where(np.isnan(x2[cut + 1:]), np.nan, x2[cut + 1:] * rng.uniform(0.2, 40.0, x2[cut + 1:].size))
    panel2.x = x2
    new = RR.run_calibrator_cell(panel2, s).fc["log_upper"].to_numpy()
    assert np.array_equal(base[: cut_i + 1], new[: cut_i + 1])               # up to and including origin `cut`
    assert not np.array_equal(base[cut_i + 1:], new[cut_i + 1:])


def test_warm_start_continuity_train_rows_unchanged_and_first_val_bound_continues_train_state(synth, loaded):
    """One uninterrupted run: the train forecasts of the full run equal those of a train-only run, and the first
    validation bound carries the state reached through train (not a cold start)."""
    panel = _panel(loaded, H=72)
    s = spec("when_known", "gated")
    full = RR.run_calibrator_cell(panel, s).fc
    tr = panel.split == "train"
    n_tr = int(tr.sum())
    train_only = R.run_calibrator(panel.x[: synth["n_train"]], panel.origins[tr], panel.b[tr], s, panel.alpha, 72, 12,
                                  regime=panel.regime[tr], eval_mask=panel.eval_mask[tr]).fc
    assert np.array_equal(full["log_upper"].to_numpy()[:n_tr], train_only["log_upper"].to_numpy())
    # replay: bars up to the first val origin, issuing only the train origins -> the state the val run starts from
    first_val = int(panel.origins[~tr][0])
    cal = EarlyFeedbackCalibrator(**s.calibrator_kwargs(panel.alpha, 72, pending_count(72, 12)))
    oi = 0
    tro = panel.origins[tr]
    for k in range(first_val + 1):
        cal.observe_bar(k, float(panel.x[k]))
        if oi < len(tro) and tro[oi] == k:
            cal.issue(k, float(panel.b[tr][oi]))
            oi += 1
    assert full["theta"].to_numpy()[n_tr] == pytest.approx(cal.theta, abs=1e-15)
    cold = R.run_calibrator(panel.x[synth["n_train"]:], panel.origins[~tr] - synth["n_train"], panel.b[~tr], s,
                            panel.alpha, 72, 12).fc
    assert cold["theta"].iloc[0] == 0.0 and full["theta"].to_numpy()[n_tr] != 0.0
    assert not np.allclose(full["log_upper"].to_numpy()[n_tr: n_tr + 30], cold["log_upper"].to_numpy()[:30])


# ====================================================================== voids, gaps, tails, outcome_table
def _cmp_tables(a: pd.DataFrame, b: pd.DataFrame) -> None:
    for c in ("err", "detect_bar", "partial"):
        assert np.array_equal(a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float), equal_nan=True), c
    # forecast_table sums y as a difference of running totals (relative error ~1e-8); outcome_table sums in bar order
    assert np.allclose(a["y"].to_numpy(dtype=float), b["y"].to_numpy(dtype=float), rtol=1e-6, atol=0, equal_nan=True)
    assert np.array_equal(np.isnan(a["y"].to_numpy(dtype=float)), np.isnan(b["y"].to_numpy(dtype=float)))
    for c in ("void", "y_known", "tail", "miss_known"):
        assert np.array_equal(a[c].to_numpy(dtype=bool), b[c].to_numpy(dtype=bool)), c
    assert np.array_equal(a["end_bar"].to_numpy(), b["end_bar"].to_numpy())


@pytest.mark.parametrize("H", [12, 72, 288])
def test_outcome_table_reproduces_the_calibrator_bit_for_bit_with_gaps_and_tail(H):
    rng = np.random.default_rng(H)
    n = 6000
    x = rng.exponential(1.0, n) * 1e-6
    x[[900, 901, 3000, 3001, 5990, 5991]] = np.nan
    origins = np.arange(11, n, 12)                       # the last windows run past the end of the series (tails)
    b = np.log(H * 1e-6 * 1.3) + rng.normal(0, 0.3, origins.size)
    gaps = np.array([900, 3000, 5990])
    near = ((origins[:, None] < gaps) & (origins[:, None] > gaps - H)).any(axis=1) | (origins > n - H)
    b[near] -= 4.0                                        # tight bounds before gaps / at the end: confirmed misses
    seen = {"tail": False, "gap_void": False, "certain_miss": False}
    for sp in (spec("delayed", "none", 0.05), spec("when_known", "gated", 0.05), spec("when_known", "expected", 0.05,
                                                                                    False)):
        res = R.run_calibrator(x, origins, b, sp, 0.1, H, 12)
        pm = RR.partial_matrix(x, origins, H)
        ot = RR.outcome_table(pm, origins, b, res.fc["log_upper"].to_numpy(), res.fc["theta"].to_numpy(),
                              res.fc["correction"].to_numpy())
        _cmp_tables(res.fc, ot)
        f = res.fc
        seen["tail"] |= bool(f["tail"].any())
        seen["gap_void"] |= bool((f["void"] & ~f["tail"]).any())
        seen["certain_miss"] |= bool((~f["y_known"] & ~f["void"]).any())
    assert seen["tail"] and seen["gap_void"]
    assert seen["certain_miss"]


def test_void_handling_at_a_planted_gap_and_confirmed_miss_semantics(synth, loaded):
    panel = _panel(loaded, H=72)
    gap = int(synth["gaps"][1])                           # a gap in val
    fc = RR.run_calibrator_cell(panel, spec("when_known", "none", 0.02)).fc
    straddle = (fc["issue_bar"] < gap) & (fc["end_bar"] >= gap)
    assert straddle.sum() >= 6
    s = fc[straddle]
    confirmed = s["detect_bar"].notna() & (s["detect_bar"] < gap)
    # unconfirmed forecasts that meet the gap are void and carry no outcome; confirmed ones are certain misses
    assert s[~confirmed]["void"].all() and s[~confirmed]["err"].isna().all()
    assert (~s[confirmed]["void"]).all() and (s[confirmed]["err"] == 1.0).all() and (~s[confirmed]["y_known"]).all()
    # certain misses count in the exceedance, void rows do not, y is unknown for the former
    summ, _ = RR.summarize_cell(fc, panel, RR.make_context(panel, small_cfg()), has_window=False, cmax=0.5, eta=0.02,
                                window_d8=24, ref_none=RR.slim_eval(fc), ref_resolved=RR.slim_eval(fc), ref_off=None,
                                theta_final=0.0)
    fe = fc[fc["in_eval"]]
    assert summ["n_void"] == int(fe["void"].sum()) and summ["n_certain_miss_unknown_y"] == int((~fe["y_known"] & ~fe["void"]).sum())
    assert np.isnan(fe[~fe["y_known"] & ~fe["void"]]["y"]).all()
    # Lemma 1 holds on the whole run (a void forecast never receives credit, ADR-003)
    out = R.lemma1_check(fc, 0.1, 0.02, panel.K, 0.0)
    assert out["lemma_i_ok"] and out["lemma_ii_ok"]


def test_labels_of_the_table_match_the_bars_and_the_exact_y_overrides_cumsum(synth, loaded):
    data, _ = loaded
    assert max(data.label_check.values()) < 1e-6
    panel = _panel(loaded, H=72)
    fc = RR.run_calibrator_cell(panel, spec("delayed", "none")).fc
    ok = fc["y"].notna().to_numpy()
    assert np.array_equal(fc["y"].to_numpy()[ok], panel.y_exact[ok])
    # a complete window: err is exactly 1{y > u}, with no float slack between y and the partial sum
    comp = fc["y_known"].to_numpy() & ~fc["void"].to_numpy()
    assert np.array_equal(fc["err"].to_numpy()[comp], (fc["y"].to_numpy()[comp] > np.exp(fc["log_upper"].to_numpy()[comp])).astype(float))


# ================================================================================== twin identities
def test_twin_identities_at_h12_and_sanity_twin_at_k5(synth, loaded):
    data, runs = loaded
    cfg = small_cfg()
    specs, bspecs = RR.calibrator_specs(cfg), RR.baseline_specs(cfg)
    r12 = RR.run_panel(("AAAUSDT", 12, 0.9, "qhar", 0), data, runs, cfg, specs, bspecs, {})
    assert r12["twin_counts"]["k0_onoff"] >= 3 and r12["twin_counts"]["k0_integrator"] >= 3
    assert not any(r12["twin_failures"].values())
    r72 = RR.run_panel(("AAAUSDT", 72, 0.9, "qhar", 0), data, runs, cfg, specs, bspecs, {})
    assert r72["twin_counts"]["none_off"] == 1 and not any(r72["twin_failures"].values())
    # at K = 0 the early arms and their twins are the same forecasts: identical summaries
    s = pd.DataFrame(r12["summary"]).set_index("arm")
    for a in ("when_known/gated", "when_known/gated[off]"):
        assert s.loc[a, "exceedance"] == s.loc["when_known/gated", "exceedance"]
        assert s.loc[a, "quantile_score_log"] == pytest.approx(s.loc["when_known/gated", "quantile_score_log"], abs=1e-15)
    assert s.loc["when_known/gated", "excess_diff_vs_off_fwd24h_k4"] == 0.0 or np.isnan(
        s.loc["when_known/gated", "excess_diff_vs_off_fwd24h_k4"])


# ======================================================================== end-to-end panel
def test_run_panel_end_to_end_structure_and_recomputability(synth, loaded):
    data, runs = loaded
    cfg = small_cfg()
    specs, bspecs = RR.calibrator_specs(cfg), RR.baseline_specs(cfg)
    res = RR.run_panel(("AAAUSDT", 72, 0.9, "qhar", 0), data, runs, cfg, specs, bspecs, {})
    df = pd.DataFrame(res["summary"])
    assert len(df) == len(specs) + len(bspecs) == 19
    t = data.tables["AAAUSDT"]
    n_val_eval = int(((t["split"] == "val") & B.finite_feature_mask(t)).sum())
    assert (df["n_eval"] == n_val_eval).all() and res["panel"]["n_eval"] == n_val_eval
    assert df.loc[df["kind"] == "calibrator", "lemma_ok"].all()
    assert set(df["kind"]) == {"calibrator", "baseline"}
    assert set(df.loc[df["kind"] == "baseline", "arm"]) == {"acmcp", "mpi", "macp", "rolling", "base"}
    assert (df["exceedance"] - 0.1).abs().max() < 0.1
    # val rows only, and never an evaluation row outside validation
    fr = pd.concat(res["frames"], ignore_index=True)
    assert set(fr["split"]) == {"val"} and fr["in_eval"].sum() == n_val_eval * len(df)
    assert list(fr.columns) == RR.FC_COLUMNS
    # metrics are recomputable from the parquet rows alone
    for (arm, eta, wo), g in fr[fr["kind"] == "calibrator"].groupby(["arm", "eta", "window_offset"]):
        fe = g[g["in_eval"]].drop(columns=["correction"]).rename(columns={"correction_c": "correction"}).sort_values("issue_bar")
        row = df[(df["arm"] == arm) & (df["eta"] == eta) & (df["window_offset"] == wo)].iloc[0]
        h = M.headline(fe.reset_index(drop=True), 0.1)
        assert h["exceedance"] == pytest.approx(row["exceedance"], abs=1e-15)
        assert h["quantile_score_log"] == pytest.approx(row["quantile_score_log"], abs=1e-12)
        assert h["mean_log_width"] == pytest.approx(row["mean_log_width"], abs=1e-12)
    # the hindsight-optimal constant offset covers at least 1 - alpha in its regime (D6')
    hs = res["hindsight"].set_index("segment")
    assert (hs["exceedance"] <= 0.1 + 1e-12).all()
    # events: the planted burst gives at least one complete forward event; n_up_events beside every CI
    assert df["n_up_events_fwd24h_k4"].max() >= 1
    assert res["events"] is not None and {"excess", "excess_ref", "excess_off", "event_set", "cell"} <= set(res["events"].columns)
    # delayed/none is its own reference
    d = df[df["arm"] == "delayed/none"].iloc[0]
    assert d["excess_diff_vs_none"] == 0.0 if d["n_up_events"] else True


def test_eval_origins_common_restricts_every_base_to_shared_origins(synth, loaded):
    data, runs = loaded
    drop = synth["preds_e"].copy()
    kill = (drop["horizon"] == 72) & drop["bar_id"].isin(data.tables["AAAUSDT"].query("split == 'val'").bar_id.iloc[100:130])
    drop.loc[kill, "b"] = np.nan
    runs2 = RR.BaseRuns(pd.concat([synth["preds_q"], drop], ignore_index=True), runs.sources, runs.keys)
    cfg = small_cfg(eval_origins="common")
    specs, bspecs = RR.calibrator_specs(cfg), []
    r_q = RR.run_panel(("AAAUSDT", 72, 0.9, "qhar", 0), data, runs2, cfg, specs, bspecs, {})
    r_e = RR.run_panel(("AAAUSDT", 72, 0.9, "ewma", 0), data, runs2, cfg, specs, bspecs, {})
    assert r_q["panel"]["n_eval"] == r_e["panel"]["n_eval"]
    cfg_own = small_cfg(eval_origins="own")
    r_q2 = RR.run_panel(("AAAUSDT", 72, 0.9, "qhar", 0), data, runs2, cfg_own, specs, bspecs, {})
    assert r_q2["panel"]["n_eval"] == r_q["panel"]["n_eval"] + 30
    # a base with holes: forecasts are simply not issued there (no row, no NaN bound)
    assert r_e["panel"]["n_issued_val"] == r_q["panel"]["n_issued_val"] - 30


# =============================================================================== baselines (AcMCP etc.)
def test_acmcp_matrices_match_cv_matrices_layout():
    rng = np.random.default_rng(0)
    n, h = 70, 4
    y = np.cumsum(rng.normal(size=n))
    F = rng.normal(size=(n, h))
    mean, err = AC.cv_matrices(y, F, initial=1, forward=True)
    b_by = {j: F[:, j - 1].copy() for j in range(1, h + 1)}
    ly_by = {j: np.concatenate([y[j:], np.full(j, np.nan)]) for j in range(1, h + 1)}
    errors, means = RR.acmcp_matrices(b_by, ly_by, h)
    assert errors.shape == err.shape and means.shape == mean.shape
    both = np.isfinite(err)
    assert np.array_equal(errors[both], err[both])
    bm = np.isfinite(mean) & np.isfinite(means)
    assert np.array_equal(means[bm], mean[bm])
    # and the offsets of the kept origins read the documented port rows (update(t) issues for target t + h)
    spec_ = RR.BaselineSpec("mpi", lr=0.1)
    params = {"ncal": 12, "rolling": False, "delta": 0.01, "ma_method": "CSS-ML"}
    off, _ = RR.acmcp_offsets("mpi", errors, means, h, 0.9, spec_, params, (h,), "off", ki=3.0)
    ref = AC.MPI(errors, means, [0.2], ncal=12, rolling=False, lr=0.1, KI=3.0, Tg=float(errors.shape[0])).run()
    up = ref.upper[0]
    for o in (20, 33, 60):
        assert off[o] == pytest.approx(up[o - 1 + h, h - 1] - F[o, h - 1], abs=1e-12)
    assert np.isnan(off[0])


@pytest.mark.parametrize("method", ["acmcp", "macp"])
def test_column_subset_trackers_equal_the_plain_port_when_all_columns_are_selected(method):
    rng = np.random.default_rng(1)
    n, h = 80, 3
    y = rng.normal(size=n).cumsum()
    F = y[:, None] + rng.normal(size=(n, h))
    mean, err = AC.cv_matrices(y, F, initial=1)
    if method == "acmcp":
        plain = AC.AcMCP(err, mean, [0.2], ncal=15, rolling=True, lr=0.1, KI=2.0, Tg=float(err.shape[0])).run()
        sub = RR.AcMCPRunner(err, mean, [0.2], columns=(1, 2, 3), score_mode="full", ncal=15, rolling=True, lr=0.1,
                             KI=2.0, Tg=float(err.shape[0])).run()
    else:
        plain = AC.MACP(err, mean, [0.2], gamma=0.02, ncal=15, rolling=True).run()
        sub = RR.MACPRunner(err, mean, [0.2], columns=(1, 2, 3), gamma=0.02, ncal=15, rolling=True).run()
    assert np.array_equal(plain.upper, sub.upper, equal_nan=True)
    assert np.array_equal(plain.lower, sub.lower, equal_nan=True)


def test_ma_only_scorecaster_equals_package_at_h1_and_differs_beyond_and_memo_is_shared():
    rng = np.random.default_rng(2)
    n = 90
    y = rng.normal(size=n).cumsum()
    F = y[:, None] + rng.normal(size=(n, 3))
    mean, err = AC.cv_matrices(y, F, initial=1)
    kw = dict(ncal=20, rolling=True, lr=0.1, KI=2.0, Tg=float(err.shape[0]))
    plain1 = AC.AcMCP(err[:, :1], mean[:, :1], [0.2], **kw).run()
    ma1 = RR.AcMCPRunner(err[:, :1], mean[:, :1], [0.2], columns=(1,), score_mode="ma_only", **kw).run()
    assert np.array_equal(plain1.upper, ma1.upper, equal_nan=True)
    full3 = RR.AcMCPRunner(err, mean, [0.2], columns=(1, 2, 3), score_mode="full", **kw).run()
    ma3 = RR.AcMCPRunner(err, mean, [0.2], columns=(3,), score_mode="ma_only", **kw).run()
    assert not np.allclose(np.nan_to_num(full3.upper[0][:, 2]), np.nan_to_num(ma3.upper[0][:, 2]))
    memo: dict = {}
    a = RR.AcMCPRunner(err, mean, [0.2], columns=(3,), score_mode="ma_only", memo=memo, **kw).run()
    n_memo = len(memo)
    b = RR.AcMCPRunner(err, mean, [0.2], columns=(3,), score_mode="ma_only", memo=memo, **{**kw, "lr": 0.3}).run()
    assert len(memo) == n_memo > 0                      # the second configuration reuses every scorecast
    assert np.array_equal(a.upper, ma3.upper, equal_nan=True)
    assert not np.array_equal(a.upper, b.upper, equal_nan=True)


@pytest.mark.parametrize("method,mode", [("mpi", "off"), ("acmcp", "ma_only"), ("macp", "off"), ("rolling", "off")])
def test_baseline_offsets_are_causal_in_the_kept_origin_clock(method, mode):
    """Perturbing the label of kept origin j changes no offset of the origins before j + h: the error of j is
    consumed at kept origin j + h, when the forecast has resolved."""
    rng = np.random.default_rng(3)
    n, h = 120, 3
    b = rng.normal(size=n)
    ly = b + rng.normal(size=n)
    params = {"ncal": 15, "rolling": True, "delta": 0.01, "ma_method": "CSS-ML"}
    sp = RR.BaselineSpec(method, lr=0.1, gamma=0.02, window=30)

    def offsets(lyv):
        e, m = RR.acmcp_matrices({h: b}, {h: lyv}, h)
        return RR.acmcp_offsets(method, e, m, h, 0.9, sp, params, (h,), mode, ki=4.0)[0]

    base = offsets(ly)
    j = 60
    ly2 = ly.copy()
    ly2[j] += 25.0
    pert = offsets(ly2)
    assert np.array_equal(base[: j + h], pert[: j + h], equal_nan=True)
    assert not np.array_equal(base[j + h:], pert[j + h:], equal_nan=True)


def test_baseline_cell_rows_share_origins_and_hold_the_offset_at_undefined_origins(synth, loaded):
    panel = _panel(loaded, H=72)
    cfg = small_cfg()
    bctx = RR.baseline_context(panel, cfg["baselines"])
    fc, info = RR.run_baseline_cell(panel, RR.BaselineSpec("mpi"), bctx, cfg["baselines"])
    assert np.array_equal(fc["issue_bar"].to_numpy(), panel.origins) and len(fc) == len(panel.origins)
    undefined = ~bctx.kept
    assert undefined.any()
    th = fc["theta"].to_numpy()
    for i in np.flatnonzero(undefined):
        assert th[i] == th[i - 1]                          # no update at an origin whose outcome is undefined
    assert info["scorecaster"] == "off" and (fc["correction"] == 0.0).all()
    # certain misses before the gap are scored like the calibrators' (the same outcome_table semantics)
    assert (fc["err"].dropna().isin([0.0, 1.0])).all()


def test_full_scorecaster_uses_intermediate_horizons_when_the_predictions_exist(synth, loaded):
    data, runs = loaded
    cfg = small_cfg()
    cfg["baselines"]["scorecast"] = "auto"
    panel = RR.build_panel(data, runs, "AAAUSDT", 72, 0.9, "qhar", 0, cfg, {}, None)
    bctx = RR.baseline_context(panel, cfg["baselines"])
    assert bctx.mode == "full" and bctx.columns == (1, 2, 3, 4, 5, 6) and len(bctx.inter) == 5
    panel_e = RR.build_panel(data, runs, "AAAUSDT", 72, 0.9, "ewma", 0, cfg, {}, None)
    assert RR.baseline_context(panel_e, cfg["baselines"]).mode == "ma_only"           # only 12, 72, 288 available
    p288 = RR.build_panel(data, runs, "AAAUSDT", 288, 0.9, "ewma", 0, cfg, {}, None)
    assert RR.baseline_context(p288, cfg["baselines"]).mode == "off"                  # MA(23) is not affordable
    assert RR.resolve_scorecast_mode("auto", 1, False, 5) == "full"
    assert RR.resolve_scorecast_mode("ma_only", 24, False, 5) == "ma_only"           # an explicit request is honoured
    with pytest.raises(ValueError):
        RR.resolve_scorecast_mode("full", 6, False, 5)


# ======================================================================== bootstrap and event machinery
def test_run_length_bootstrap_sums_equal_gathered_sums():
    rng = np.random.default_rng(0)
    n, n_boot = 300, 50
    idx = M.stationary_block_bootstrap_indices(n, 12, n_boot, rng)
    runs = RR.compress_block_bootstrap(idx)
    v = rng.normal(size=n)
    v[::17] = np.nan
    expected = np.where(np.isfinite(v), v, 0.0)[idx].sum(axis=1)
    assert np.allclose(runs.sums(v), expected, atol=1e-10)
    assert len(runs.row) < idx.size / 3                            # blocks of mean length 12 compress well


def test_d5_shared_matches_metrics_d5_point_estimates_and_ci_without_voids(synth, loaded):
    panel = _panel(loaded, H=72)
    fc = RR.run_calibrator_cell(panel, spec("when_known", "gated")).fc
    fe = fc[fc["in_eval"]].reset_index(drop=True)
    fe = fe[~fe["void"]].reset_index(drop=True) if fe["void"].any() else fe
    L = 12
    ref = M.d5_paired_conditional_miss(fe, L, n_boot=0)
    n_elig = ref["n_eligible"]
    idx = M.stationary_block_bootstrap_indices(n_elig, 24, 200, np.random.default_rng(0))
    full = M.d5_paired_conditional_miss(fe, L, idx=idx)
    mine = RR.d5_shared(fe, L, RR.compress_block_bootstrap(idx))
    for k in ("diff", "cf_diff", "n_pos", "n_zero", "n_eligible", "miss_given_pos", "miss_given_zero"):
        assert mine[k] == pytest.approx(full[k], rel=1e-12, abs=1e-12, nan_ok=True), k
    if len(fe) - L == n_elig:                                      # no void: the same resampled positions
        for k in ("diff_lo", "diff_hi", "cf_diff_lo", "cf_diff_hi"):
            assert mine[k] == pytest.approx(full[k], rel=1e-9, abs=1e-9, nan_ok=True), k


def test_forward_events_match_the_event_definition_sweep_script():
    spec_ = importlib.util.spec_from_file_location("eds", ROOT / "scripts" / "event_definition_sweep.py")
    eds = importlib.util.module_from_spec(spec_)
    sys.modules["eds"] = eds
    spec_.loader.exec_module(eds)
    x = synth_series(20 * 288, seed=11, burst=(9 * 288, 10 * 288 + 100), gaps=[5 * 288 + 3])
    x[14 * 288: 14 * 288 + 60] *= 30.0
    for k in (3.0, 4.0):
        mine = RR.forward_up_events(x, k, 288, 288, 3, 864)
        ratio_fwd = eds.forward_ratio(x, 288, 288, 288, median_days=3)
        _, ref = RR.trailing_ratio_parts(x, 288, 3)
        trail = eds.ratio_series(x, 288, 288, median_days=3)
        theirs = eds.forward_up_events(ratio_fwd, trail, k, 864)
        assert np.array_equal(mine, theirs) and mine.size >= 1, k
    ev = RR.event_sets_for_symbol(x, {"median_days": 3, "expost_k": [2, 3], "forward_k": [4, 3], "forward_bars": 288,
                                      "min_separation_bars": 864, "down_set": "expost_k2"}, 72, 12, 0)[0]
    assert set(ev) == {"expost_k2", "expost_k3", "fwd24h_k4", "fwd24h_k3"}
    up = M.shift_events(x, 288, 2.0, median_days=3, min_separation=864)
    assert np.array_equal(ev["expost_k2"]["bar"].to_numpy(), up["bar"].to_numpy())
    # the forward label looks ahead: it is NOT causal (documented); the ex-post detector is
    x2 = x.copy()
    x2[-300:] *= 50.0
    assert not np.array_equal(RR.forward_up_events(x2, 4.0, 288, 288, 3, 864), RR.forward_up_events(x, 4.0, 288, 288, 3, 864))
    assert np.array_equal(M.shift_events(x2, 288, 2.0, median_days=3).query("bar < %d" % (x.size - 300 - 288))["bar"],
                          M.shift_events(x, 288, 2.0, median_days=3).query("bar < %d" % (x.size - 300 - 288))["bar"])


def test_event_clusters_chain_events_of_both_symbols():
    bars = np.array([1000, 1500, 9000, 9100, 30000, 400])
    cid = RR.event_clusters(bars, 864)
    assert cid[0] == cid[1] == cid[5] and cid[2] == cid[3] and len({cid[0], cid[2], cid[4]}) == 3
    assert RR.event_clusters(np.array([], dtype=int), 864).size == 0


def test_rv_terciles_and_hindsight_offsets():
    rng = np.random.default_rng(0)
    rv = np.exp(rng.normal(size=600))
    mask = np.arange(600) >= 100
    lab = RR.rv_tercile_labels(rv, mask)
    assert (lab[:100] == "other").all()
    counts = pd.Series(lab[mask]).value_counts()
    assert counts.max() - counts.min() <= 2
    assert rv[mask][lab[mask] == "calm"].max() < rv[mask][lab[mask] == "high"].min()
    b = rng.normal(size=600)
    ly = b + rng.normal(size=600) * (1 + (lab == "high"))
    hs = RR.hindsight_offsets(b[mask], ly[mask], lab[mask], 0.1)
    assert (hs["exceedance"] <= 0.1 + 1e-12).all() and hs.loc["high", "delta_star"] > hs.loc["calm", "delta_star"]


def test_pooled_cluster_h1_shares_resampled_clusters_across_arms_and_suppresses_small_n():
    rows = []
    rng = np.random.default_rng(0)
    bars = {"A": [1000, 20000, 40000, 60000, 80000, 100000, 120000], "B": [1300, 20100, 40050, 61000, 81000, 100500, 123000]}
    for sym, bl in bars.items():
        for cell, shift in (("armX", -2.0), ("armY", 0.0)):
            for k, bar in enumerate(bl):
                ref = float(rng.normal(8, 1))
                rows.append({"symbol": sym, "horizon": 72, "level": 0.9, "base": "qhar", "seed": 0, "event_set": "fwd24h_k4",
                             "cell": cell, "event_bar_id": bar, "excess": ref + shift, "excess_ref": ref, "excess_off": ref + shift / 2,
                             "kind": "calibrator", "arm": cell, "integrator": "when_known", "correction": "gated",
                             "use_early": True, "eta": 0.02, "window_offset": 24, "kappa": 2.0, "tau": 0.0, "deadband": "hard",
                             "cmax": 0.5, "lr": np.nan, "ki_scale": np.nan, "gamma": np.nan})
    ev = pd.DataFrame(rows)
    out = RR.pooled_cluster_h1(ev, 864, 400, 0.95, seed=0, min_clusters=5)
    # 60000/61000, 80000/81000 and 120000/123000 are more than 864 bars apart: 10 clusters from 14 events
    assert (out["n_clusters"] == 10).all() and (out["n_events"] == 14).all()
    x = out.set_index("cell")
    assert x.loc["armX", "diff_vs_none"] == pytest.approx(-2.0) and x.loc["armY", "diff_vs_none"] == pytest.approx(0.0)
    assert x.loc["armX", "diff_none_hi"] < 0 < x.loc["armY", "diff_none_hi"] + 1e-9
    assert x.loc["armY", "diff_none_lo"] == x.loc["armY", "diff_none_hi"] == 0.0
    assert x.loc["armX", "diff_vs_off"] == pytest.approx(-1.0)
    few = RR.pooled_cluster_h1(ev[ev["event_bar_id"] < 45000], 864, 400, 0.95, seed=0, min_clusters=5)
    assert few["diff_none_lo"].isna().all() and few["diff_vs_none"].notna().all()


# ==================================================================================== script + guards
def _import_script():
    spec_ = importlib.util.spec_from_file_location("run_calibrators_script", ROOT / "scripts" / "run_calibrators.py")
    mod = importlib.util.module_from_spec(spec_)
    sys.modules["run_calibrators_script"] = mod
    spec_.loader.exec_module(mod)
    return mod


def test_script_end_to_end_on_the_synthetic_fixture_and_never_overwrites(synth, tmp_path):
    cfg = small_cfg()
    cfg["store"] = {"forecasts": "headline", "splits": ["val"], "headline": {"eta": [0.02]},
                    "headline_baselines": {"mpi": {"lr": [0.1]}}}
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump({k: v for k, v in cfg.items() if k not in ("quick_mode", "profile", "config_path")}))
    script = _import_script()
    out = tmp_path / "res"
    argv = ["--config", str(cpath), "--base-config", str(synth["base_config"]), "--data", str(synth["data_dir"]),
            "--bases", str(synth["pq"]), str(synth["pe"]), "--out", str(out), "--workers", "1"]
    opened: list[str] = []
    orig_read = pd.read_parquet

    def spy(path, *a, **k):
        opened.append(str(path))
        return orig_read(path, *a, **k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pd, "read_parquet", spy)
        assert script.main(argv) == 0
    allowed = {"train.parquet", "val.parquet", "bars_train.parquet", "bars_val.parquet", "qhar.parquet", "ewma.parquet"}
    assert opened and {Path(p).name for p in opened} <= allowed       # nothing but train / val / bars / the given bases
    assert not any("test" in Path(p).parts[-2:] or Path(p).name.startswith("test") for p in opened)
    assert script.main(argv) == 0
    runs_ = sorted(p for p in out.iterdir() if p.is_dir())
    assert len(runs_) == 2 and runs_[0].name != runs_[1].name
    rd = runs_[0]
    for f in ("forecasts.parquet", "summary.csv", "events.parquet", "h1_pooled.csv", "selection.csv", "selection_overall.csv",
              "selection_consistency.csv", "selection.md", "feasibility.csv", "hindsight_offsets.csv", "panels.csv", "meta.json"):
        assert (rd / f).exists(), f
    meta = json.loads((rd / "meta.json").read_text())
    for k in ("git_sha", "config", "bases", "seed", "versions", "wall_seconds", "profile_seconds", "identity_checks",
              "data", "sealed_test_read"):
        assert k in meta
    assert meta["sealed_test_read"] is False and meta["identity_checks"]["n_failures"] == 0
    assert {b["run_id"] for b in meta["bases"]} == {"synth0"} or len(meta["bases"]) == 2
    assert all(len(b["sha256"]) == 64 for b in meta["bases"])
    summ = pd.read_csv(rd / "summary.csv")
    n_panels = 1 * 2 * 1 * 2                                  # symbols x horizons x levels x bases
    assert len(summ) == n_panels * (len(RR.calibrator_specs(cfg)) + len(RR.baseline_specs(cfg)))
    sel = pd.read_csv(rd / "selection.csv")
    assert {"acmcp", "mpi", "macp", "rolling", "delayed/none", "when_known/gated"} <= set(sel["arm"])
    assert "base" not in set(sel["arm"])                      # the raw base has no free parameter: not a contestant
    fcs = pd.read_parquet(rd / "forecasts.parquet")
    assert set(fcs["split"]) == {"val"} and set(fcs["kind"]) == {"calibrator", "baseline"}
    assert (fcs[fcs["kind"] == "baseline"]["arm"] == "mpi").all()           # headline_baselines keeps mpi lr=0.1 only


def test_select_baselines_uses_the_pre_registered_criterion():
    script = _import_script()
    import select_rule as SR

    rows = []
    for lr, exc, score, excess in ((0.05, 0.103, 0.20, 3.0), (0.1, 0.101, 0.18, 5.0), (0.2, 0.130, 0.10, 1.0),
                                   (0.3, 0.099, 0.18, 2.0)):
        rows.append({"arm": "mpi", "seed": 0, "family": "AAA", "base": "qhar", "K": 5, "level": 0.9, "alpha": 0.1,
                     "exceedance": exc, "quantile_score_log": score, "excess_mean_fwd24h_k4": excess, "lr": lr,
                     "ki_scale": 1.0, "gamma": np.nan, "integrator": "mpi", "correction": "none", "use_early": False,
                     "eta": np.nan, "window_offset": 0, "kappa": np.nan, "tau": np.nan, "deadband": "", "cmax": 0.0,
                     "mean_log_width": -7.0, "cell": f"mpi lr={lr}"})
    w = script.select_baselines(pd.DataFrame(rows), 0.01, "excess_mean_fwd24h_k4", SR)
    assert len(w) == 1 and w.iloc[0]["feasible"] and w.iloc[0]["label"].startswith("mpi lr=0.3")   # infeasible lr=0.2 dropped,
    assert w.iloc[0]["tie_broken"] and w.iloc[0]["n_feasible"] == 3                                  # tie on score -> fewer excess misses


def test_nothing_reads_the_sealed_test_set():
    """Static guard (as tests/test_leakage_audit.py): the runner and the script name no sealed path, every reader
    goes through the sealed-path checks, and the sealed loaders refuse test paths."""
    for path in (ROOT / "src" / "evf" / "real_runner.py", ROOT / "scripts" / "run_calibrators.py"):
        src = path.read_text()
        code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("#"))
        code_nodoc = re.sub(r'""".*?"""', "", code, flags=re.S)
        assert not re.search(r"processed[/\\]test|test\.parquet|EVF_FINAL_EVAL|final_eval", code_nodoc), path.name
    rr = (ROOT / "src" / "evf" / "real_runner.py").read_text()
    # every parquet read in the library sits in a function that checks the path first
    for m in re.finditer(r"read_parquet\(", rr):
        window = rr[max(0, m.start() - 400): m.start()]
        assert "assert_not_sealed" in window or "load_bars_before_sealed" in window, rr[m.start() - 80: m.start() + 40]
    assert "load_bars_before_sealed" in rr and "assert_not_sealed" in rr


def test_sealed_paths_are_refused(synth, tmp_path):
    sealed = tmp_path / "processed" / "test"
    sealed.mkdir(parents=True)
    with pytest.raises(SealedDataError):
        RR.load_real_data(sealed, synth["base_config"], ["AAAUSDT"])
    (tmp_path / "processed" / "test.parquet").write_bytes(b"x")
    with pytest.raises(SealedDataError):
        RR.load_base_runs([tmp_path / "processed" / "test.parquet"])
    with pytest.raises(SealedDataError):
        RR.load_base_runs([sealed / "base_preds.parquet"])


def test_duplicate_base_predictions_are_refused(synth):
    with pytest.raises(ValueError, match="more than one file"):
        RR.load_base_runs([synth["pq"], synth["pq"]])


def test_script_runs_with_two_worker_processes(synth, tmp_path):
    """The multi-process path (spawn): same cells as the single-process run, in the same order."""
    import subprocess

    cfg = small_cfg()
    cfg["horizons"] = [72]
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump({k: v for k, v in cfg.items() if k not in ("quick_mode", "profile", "config_path")}))
    outs = {}
    for w in (1, 2):
        out = tmp_path / f"res{w}"
        cmd = [sys.executable, str(ROOT / "scripts" / "run_calibrators.py"), "--config", str(cpath), "--base-config",
               str(synth["base_config"]), "--data", str(synth["data_dir"]), "--bases", str(synth["pq"]), str(synth["pe"]),
               "--out", str(out), "--workers", str(w)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        outs[w] = pd.read_csv(next(out.iterdir()) / "summary.csv")
    a, b = outs[1], outs[2]
    cols = ["symbol", "horizon", "base", "arm", "exceedance", "quantile_score_log", "mean_log_width", "excess_mean"]
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_single_bar_driven_forward_events_are_flagged_and_the_mb_set_drops_them():
    n = 20 * 288
    rng = np.random.default_rng(0)
    x = 1e-6 * rng.exponential(1.0, n)
    x[12 * 288 + 50] = 1e-6 * 288 * 30                       # one 5-minute bar carries 30 days' worth of a day's RV
    x[16 * 288: 17 * 288 + 100] *= 8.0                       # a sustained burst
    bars, share = RR.forward_up_events(x, 4.0, 288, 288, 3, 864, with_flags=True)
    assert np.array_equal(bars, RR.forward_up_events(x, 4.0, 288, 288, 3, 864))
    single = share > 0.5
    assert single.sum() >= 1 and (~single).sum() >= 1
    assert single[bars < 13 * 288].all() and not single[(bars > 14 * 288) & (bars < 17 * 288)].any()
    assert share[bars < 13 * 288].min() > 0.9 and share[(bars > 14 * 288) & (bars < 17 * 288)].max() < 0.1
    cfg = {"median_days": 3, "expost_k": [2], "forward_k": [4, 3], "forward_bars": 288, "min_separation_bars": 864,
           "multibar_k": [4]}
    sets, _ = RR.event_sets_for_symbol(x, cfg, 72, 12, 0)
    assert "fwd24h_k4_mb" in sets and "fwd24h_k3_mb" not in sets
    assert len(sets["fwd24h_k4_mb"]) == len(sets["fwd24h_k4"]) - int(sets["fwd24h_k4"]["single_bar"].sum())
    assert not sets["fwd24h_k4_mb"]["single_bar"].any()


def test_rolling_empirical_quantile_offsets_use_resolved_residuals_only_and_base_is_the_raw_bound(synth, loaded):
    rng = np.random.default_rng(5)
    n, h, W = 150, 3, 20
    b = rng.normal(size=n)
    ly = b + rng.normal(size=n)
    e, m = RR.acmcp_matrices({h: b}, {h: ly}, h)
    sp = RR.BaselineSpec("rolling", window=W)
    off, _ = RR.acmcp_offsets("rolling", e, m, h, 0.9, sp, {}, (h,), "off", ki=1.0)
    s = ly - b
    for o in (h + W, 60, 99, n - 1):
        win = s[o - h - W + 1: o - h + 1]                      # residuals of origins o-h-W+1 .. o-h: resolved by o
        assert off[o] == pytest.approx(np.quantile(win, 0.9, method="higher"), abs=1e-12)
    assert np.isnan(off[0]) and np.isnan(off[h + 5])           # fewer than min(W, 24) resolved residuals: not issued
    # raw base: offset 0, exceedance of the uncalibrated bound
    panel = _panel(loaded, H=72)
    cfg = small_cfg()
    bctx = RR.baseline_context(panel, cfg["baselines"])
    fc, info = RR.run_baseline_cell(panel, RR.BaselineSpec("base"), bctx, cfg["baselines"])
    assert (fc["theta"] == 0.0).all() and np.array_equal(fc["log_upper"].to_numpy(), panel.b)
    comp = fc["y_known"].to_numpy() & ~fc["void"].to_numpy()
    assert np.array_equal(fc["err"].to_numpy()[comp], (panel.log_y[comp] > panel.b[comp]).astype(float))
    fr, _ = RR.run_baseline_cell(panel, RR.BaselineSpec("rolling", window=48), bctx, cfg["baselines"])
    assert np.array_equal(fr["issue_bar"].to_numpy(), panel.origins) and np.isfinite(fr["log_upper"]).all()
