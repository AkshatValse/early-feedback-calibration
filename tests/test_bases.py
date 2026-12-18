"""Tests for src/evf/bases.py and scripts/fit_bases.py (Phase 3, task 3.1: EWMA and quantile-HAR bases).

Synthetic tables are built with the REAL pipeline code (evf.features.make_features, evf.labels.make_labels)
from simulated 5-minute bars, so the column set, NaN structure (HAR warm-up, an exchange gap) and label
conventions match data/processed/{train,val}.parquet. Covered:

  * EWMA: decay derivation, calendar-time weights, gap skipping, burn-in, causality, agreement of the hourly
    EWMA with an exact 5-minute EWMA, and that the train-calibrated multiplier reproduces the target
    exceedance on train;
  * QHAR: design (exact duplicate column dropped), QuantReg output shape / NaN rows / in-sample coverage,
    ADR-001 clipping and the clip counters;
  * the base-prediction contract (columns, dtypes, keys, row count, seed 0, clipped b);
  * anti-leakage: changing any val row after origin k changes neither the train-fitted parameters nor any
    prediction at or before k (and the perturbation is shown to be effective);
  * diagnostics (B_hat, raw exceedance, pinball) on hand-made arrays;
  * the script: outputs, meta.json keys, no overwrite, refusal of a sealed data directory;
  * one cheap real-data check (EWMA only, skipped if the processed files are absent): clip never active on val.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evf import bases as B
from evf.features import (
    BAR_NS,
    FEATURE_COLUMNS,
    compute_returns,
    issue_times,
    make_features,
    origin_ids,
)
from evf.labels import make_labels
from evf.sealed import SealedDataError

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = [12, 72, 288]
LEVELS = [0.90, 0.95]
SYMBOLS = ("BTCUSDT", "ETHUSDT")
N_DAYS, N_TRAIN_DAYS = 110, 80
START_BAR = int(pd.Timestamp("2022-01-01", tz="UTC").value // BAR_NS)


def _load_script():
    spec = importlib.util.spec_from_file_location("fit_bases", ROOT / "scripts" / "fit_bases.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fit_bases"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------ synthetic data
def _simulate_frame(seed: int, n_days: int = N_DAYS, gap: tuple[int, int] | None = (9000, 9040)) -> pd.DataFrame:
    """A canonical bar frame (index bar_id; close, volume, missing, r, x) with a slow log-vol AR(1) and a gap."""
    rng = np.random.default_rng(seed)
    n = n_days * 288
    hours = n // 12 + 1
    log_vol = np.zeros(hours)
    shocks = rng.standard_normal(hours) * 0.12
    for i in range(1, hours):
        log_vol[i] = 0.985 * log_vol[i - 1] + shocks[i]
    sigma = 1.0e-3 * np.exp(0.5 * np.repeat(log_vol, 12)[:n])
    r = sigma * rng.standard_normal(n)
    frame = pd.DataFrame({"close": 100.0 * np.exp(np.cumsum(r)), "volume": rng.lognormal(3.0, 0.4, n),
                          "missing": np.zeros(n, dtype=bool)},
                         index=pd.Index(START_BAR + np.arange(n, dtype=np.int64), name="bar_id"))
    if gap is not None:
        frame.iloc[gap[0]:gap[1], frame.columns.get_loc("missing")] = True
    r_ret, x = compute_returns(frame)
    frame["r"], frame["x"] = r_ret, x
    return frame


def _symbol_table(symbol: str, seed: int) -> pd.DataFrame:
    frame = _simulate_frame(seed)
    origins = origin_ids(frame.index)
    origins = origins[~frame["missing"].to_numpy()[origins.to_numpy() - START_BAR]]    # own bar must exist
    feats = make_features(frame, None, origins)
    labels = make_labels(frame, origins, HORIZONS)
    out = pd.concat([feats, labels], axis=1).reset_index()
    out.insert(0, "symbol", symbol)
    out.insert(2, "close_time", issue_times(out["bar_id"]) - pd.Timedelta(1, unit="ms"))
    val_start = START_BAR + N_TRAIN_DAYS * 288
    out["split"] = np.where(out["bar_id"] < val_start, "train", "val")
    keep = ~((out["split"] == "train") & (out["bar_id"] + max(HORIZONS) >= val_start))   # purge crossing windows
    return out[keep].reset_index(drop=True)


@pytest.fixture(scope="module")
def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    full = pd.concat([_symbol_table(s, 100 + i) for i, s in enumerate(SYMBOLS)], ignore_index=True)
    train = full[full["split"] == "train"].reset_index(drop=True)
    val = full[full["split"] == "val"].reset_index(drop=True)
    return train, val


@pytest.fixture(scope="module")
def built(tables):
    train, val = tables
    return B.build_base_predictions(train, val, ["ewma", "qhar"], HORIZONS, LEVELS)


def test_synthetic_tables_look_like_the_real_ones(tables):
    train, val = tables
    for tab in (train, val):
        assert {"symbol", "bar_id", "close_time", "split", *FEATURE_COLUMNS} <= set(tab.columns)
        for h in HORIZONS:
            assert {f"y_{h}", f"void_{h}", f"log_y_{h}"} <= set(tab.columns)
    assert not B.finite_feature_mask(train).all()          # HAR warm-up and the gap leave non-finite rows
    assert B.finite_feature_mask(train).sum() > 2000 and B.finite_feature_mask(val).sum() > 1000
    assert train["void_12"].any() and train["rv_1h"].isna().any()
    assert (train["har_d"].dropna() == train["rv_24h"].dropna()).all()    # the duplicate the QHAR design must drop


# ------------------------------------------------------------------------------------------- EWMA
def test_lambda_derivation_from_daily_decay():
    lam5, lam1 = B.ewma_lambda(0.94, 288), B.ewma_lambda(0.94, 24)
    assert math.isclose(lam5 ** 288, 0.94, rel_tol=1e-12) and math.isclose(lam1 ** 24, 0.94, rel_tol=1e-12)
    assert math.isclose(lam1, lam5 ** 12, rel_tol=1e-12)
    assert 0.9997 < lam5 < 0.9998
    with pytest.raises(ValueError):
        B.ewma_lambda(0.94, 0)


def test_ewma_constant_series_burn_in_and_scale():
    lam = B.ewma_lambda(0.94, 24)
    ids = START_BAR + 12 * np.arange(1500)
    out = B.ewma_sigma2_per_bar(ids, np.full(1500, 6.0e-5), lam, min_weight_frac=0.75)
    first = int(np.flatnonzero(np.isfinite(out))[0])
    assert abs(first + 1 - math.log(0.25) / math.log(lam)) < 1.5        # n observations when 1 - lam^n = 0.75
    assert np.isnan(out[:first]).all() and np.allclose(out[first:], 6.0e-5 / 12)   # normalised weights: no bias


def test_ewma_weights_follow_calendar_time_and_skip_gaps():
    lam = 0.9
    ids = np.array([0, 60])                                              # observations 5 hours apart
    out = B.ewma_sigma2_per_bar(ids, np.array([2.0, 5.0]), lam, min_weight_frac=1e-9)
    assert math.isclose(out[1], (lam ** 5 * 2.0 + 5.0) / (lam ** 5 + 1.0) / 12, rel_tol=1e-12)
    ids = np.array([0, 12, 24])                                          # a NaN hour in the middle is skipped
    out = B.ewma_sigma2_per_bar(ids, np.array([2.0, np.nan, 5.0]), lam, min_weight_frac=1e-9)
    assert math.isclose(out[1], 2.0 / 12) and math.isclose(out[2], (lam ** 2 * 2.0 + 5.0) / (lam ** 2 + 1.0) / 12)
    assert np.isnan(B.ewma_sigma2_per_bar(np.array([0]), np.array([np.nan]), lam, 1e-9)).all()
    with pytest.raises(ValueError):
        B.ewma_sigma2_per_bar(np.array([5, 5]), np.array([1.0, 1.0]), lam)


def test_ewma_is_causal():
    rng = np.random.default_rng(3)
    ids = START_BAR + 12 * np.cumsum(rng.integers(1, 4, size=900))      # irregular spacing (gaps)
    rv = rng.lognormal(-9.0, 0.6, size=900)
    rv[rng.random(900) < 0.05] = np.nan
    lam = B.ewma_lambda(0.94, 24)
    base = B.ewma_sigma2_per_bar(ids, rv, lam, 0.2)
    j = 500
    rv2 = rv.copy()
    rv2[j + 1:] = rng.lognormal(-5.0, 1.0, size=900 - j - 1)
    out = B.ewma_sigma2_per_bar(ids, rv2, lam, 0.2)
    np.testing.assert_array_equal(out[: j + 1], base[: j + 1])
    assert not np.allclose(out[j + 1:], base[j + 1:], equal_nan=True)


def test_hourly_ewma_agrees_with_the_exact_five_minute_ewma():
    """The hourly-series EWMA is the 5-minute RiskMetrics EWMA up to the flat-within-hour weights (<= 0.24%)."""
    rng = np.random.default_rng(11)
    n_hours = 24 * 160
    sigma_hour = 1.0e-3 * np.exp(0.5 * np.repeat(np.cumsum(rng.standard_normal(n_hours)) * 0.05, 12))
    x = (sigma_hour * rng.standard_normal(n_hours * 12)) ** 2
    lam5 = B.ewma_lambda(0.94, 288)
    num = den = 0.0
    exact = np.empty(x.size)
    for k, v in enumerate(x):                                            # normalised 5-minute EWMA
        num = lam5 * num + v
        den = lam5 * den + 1.0
        exact[k] = num / den
    rv_1h = x.reshape(n_hours, 12).sum(axis=1)
    ids = START_BAR + 12 * np.arange(1, n_hours + 1) - 1                 # origin = last bar of each hour
    hourly = B.ewma_sigma2_per_bar(ids, rv_1h, B.ewma_lambda(0.94, 24), min_weight_frac=0.75)
    at_origin = exact[11::12]
    ok = np.isfinite(hourly)
    assert ok.sum() > 3000
    np.testing.assert_allclose(hourly[ok], at_origin[ok], rtol=0.01)


def test_ewma_matches_pandas_time_based_ewm(tables):
    """Independent implementation: pandas ewm(halflife, times) with adjust=True is the same normalised
    calendar-time EWMA (NaN hours skipped, elapsed time still counted), across the exchange gap and the
    train/val purge hole."""
    train, val = tables
    both = pd.concat([train, val], ignore_index=True)
    sig = B.ewma_sigma2_table(both)
    lam = B.ewma_lambda(0.94, 24)
    for sym in SYMBOLS:
        sel = (both["symbol"] == sym).to_numpy()
        d = both[sel].sort_values("bar_id")
        hours = pd.DatetimeIndex(((d["bar_id"].to_numpy() + 1) * BAR_NS).astype("datetime64[ns]"))
        ref = (d["rv_1h"].reset_index(drop=True)
               .ewm(halflife=pd.Timedelta(hours=math.log(0.5) / math.log(lam)), times=hours, adjust=True)
               .mean().to_numpy() / 12)
        mine = sig[sel][np.argsort(both["bar_id"].to_numpy()[sel], kind="stable")]
        ok = np.isfinite(mine)
        assert ok.sum() > 1000 and np.diff(d["bar_id"].to_numpy()).max() > 12      # irregular spacing was exercised
        np.testing.assert_allclose(mine[ok], ref[ok], rtol=1e-9)


def test_multiplier_reproduces_target_exceedance_on_train(tables):
    train, val = tables
    both = pd.concat([train, val], ignore_index=True)
    sigma2 = B.ewma_sigma2_table(both)[: len(train)]
    mult = B.fit_ewma_multipliers(train, sigma2, HORIZONS, LEVELS)
    assert set(mult) == {(h, lv) for h in HORIZONS for lv in LEVELS}
    for h in HORIZONS:
        ok = B.fit_row_mask(train, h) & np.isfinite(sigma2)
        n = int(ok.sum())
        for lv in LEVELS:
            b = B.ewma_log_bound(sigma2, h, mult[(h, lv)])
            exc = B.raw_exceedance(b[ok], train[f"log_y_{h}"].to_numpy()[ok], np.zeros(n, dtype=bool))
            # the quantile row itself sits on the bound up to rounding, so exceedance = target within +-1/n
            assert abs(exc - (1 - lv)) <= 2.0 / n, (h, lv, exc, n)
        assert mult[(h, 0.90)] < mult[(h, 0.95)]


def test_multiplier_needs_enough_rows(tables):
    train, _ = tables
    with pytest.raises(ValueError, match="usable rows"):
        B.fit_ewma_multipliers(train, np.full(len(train), np.nan), [12], [0.9])


# --------------------------------------------------------------------------------- clipping / bounds
def test_clip_bounds_and_apply_clip():
    rng = np.random.default_rng(0)
    y = rng.normal(-8.0, 1.0, 20_000)
    tab = pd.DataFrame({"log_y_12": y, "void_12": False})
    tab.loc[:49, "void_12"] = True                         # void rows are excluded ...
    tab.loc[:49, "log_y_12"] = 1.0e6                       # ... even with absurd values
    tab.loc[50:59, "log_y_12"] = np.nan
    s = B.BaseSettings(clip_quantile=1e-3, clip_margin=0.5)
    (lo, hi), = B.clip_bounds(tab, [12], s).values()
    ok = tab["log_y_12"].to_numpy()[60:]
    assert math.isclose(lo, np.quantile(ok, 1e-3) - 0.5) and math.isclose(hi, np.quantile(ok, 1 - 1e-3) + 0.5)
    b, n_lo, n_hi = B.apply_clip(np.array([-100.0, lo, (lo + hi) / 2, hi, 100.0, np.nan, -np.inf, np.inf]), lo, hi)
    assert (n_lo, n_hi) == (2, 2) and np.isnan(b[5]) and b[0] == lo and b[4] == hi and b[6] == lo and b[7] == hi
    assert B.BaseSettings().clip_quantile == 1e-4 and B.BaseSettings().clip_margin == 1.0


def test_settings_from_config_and_validation():
    s = B.BaseSettings.from_config({"bases": {"lambda_daily": 0.97}})
    assert s.lambda_daily == 0.97 and s.min_weight_frac == B.BaseSettings().min_weight_frac
    assert B.BaseSettings.from_config({}) == B.BaseSettings()
    with pytest.raises(ValueError, match="unknown"):
        B.BaseSettings.from_config({"bases": {"lamda": 0.9}})
    with pytest.raises(ValueError):
        B.BaseSettings(lambda_daily=1.0).validate()


# ------------------------------------------------------------------------------------------- QHAR
def test_qhar_design_drops_the_exact_duplicate_and_is_full_rank(tables):
    train, _ = tables
    spec = B.build_qhar_spec(train)
    assert spec.dropped == {"log_har_d": "log_rv_24h"}
    assert spec.columns[0] == "const" and "log_har_d" not in spec.columns and "log_rv_24h" in spec.columns
    assert spec.symbols == tuple(sorted(SYMBOLS)) and "sym_ETHUSDT" in spec.columns and "sym_BTCUSDT" not in spec.columns
    assert sum(c.startswith("hour_") for c in spec.columns) == 23 and sum(c.startswith("dow_") for c in spec.columns) == 6
    x = B.qhar_matrix(train, spec)
    assert x.shape == (len(train), len(spec.columns))
    ok = B.finite_feature_mask(train)
    assert np.isfinite(x[ok]).all() and np.isnan(x[~ok]).all()          # whole row NaN iff features not finite
    assert np.linalg.matrix_rank(x[ok]) == x.shape[1]
    for c in spec.mean:                                                 # continuous columns standardised on train rows
        col = x[ok][:, spec.columns.index(c)]
        assert abs(col.mean()) < 1e-9 and abs(col.std() - 1) < 1e-9


def test_qhar_design_rejects_unseen_symbols_and_drops_absent_dummies(tables):
    train, val = tables
    spec = B.build_qhar_spec(train)
    odd = val.copy()
    odd.loc[odd.index[0], "symbol"] = "XRPUSDT"
    with pytest.raises(ValueError, match="not in the train fit rows"):
        B.qhar_matrix(odd, spec)
    few = np.zeros(len(train), dtype=bool)
    few[np.flatnonzero(B.finite_feature_mask(train))[:200]] = True      # 200 consecutive-ish rows: some hours absent
    small = B.build_qhar_spec(train, fit_mask=few)                      # these rows are all BTCUSDT: the ETH dummy is constant
    assert small.dropped == {"log_har_d": "log_rv_24h", "sym_ETHUSDT": B.CONSTANT_TWIN}
    fit = B.fit_qhar(train, small, [72], [0.9], fit_mask=few)[(72, 0.9)]  # still full rank, fits, and predicts for ETH rows
    assert fit.params.shape == (len(small.columns),) and np.isfinite(B.qhar_log_bound(B.qhar_matrix(val, small), fit)[B.finite_feature_mask(val)]).all()


def test_quantreg_output_shape_nan_rows_coverage_and_clip(tables):
    train, val = tables
    spec = B.build_qhar_spec(train)
    fits = B.fit_qhar(train, spec, [72], LEVELS)
    both = pd.concat([train, val], ignore_index=True)
    x = B.qhar_matrix(both, spec)
    mask = B.finite_feature_mask(both)
    for lv in LEVELS:
        fit = fits[(72, lv)]
        assert fit.params.shape == (len(spec.columns),) and not fit.hit_max_iter and fit.iterations > 1
        raw = B.qhar_log_bound(x, fit)
        assert raw.shape == (len(both),) and np.isnan(raw[~mask]).all() and np.isfinite(raw[mask]).all()
        ok = B.fit_row_mask(train, 72)
        exc = np.mean(train["log_y_72"].to_numpy()[ok] > raw[: len(train)][ok])
        assert abs(exc - (1 - lv)) < 0.02                               # in-sample: a QR fit covers ~level
    with pytest.raises(ValueError, match="columns"):
        B.qhar_log_bound(x[:, :-1], fits[(72, 0.9)])


def test_clip_counters_match_a_manual_count(tables):
    train, val = tables
    s = B.BaseSettings(clip_quantile=0.2, clip_margin=0.0)             # absurdly tight range: clipping is common
    res = B.build_base_predictions(train, val, ["qhar", "ewma"], [72], [0.9], s)
    lo, hi = res.info["clip"]["72"]["lo"], res.info["clip"]["72"]["hi"]
    spec = B.build_qhar_spec(train, s)
    fit = B.fit_qhar(train, spec, [72], [0.9], s)[(72, 0.9)]
    both = pd.concat([train, val], ignore_index=True)
    raw = B.qhar_log_bound(B.qhar_matrix(both, spec), fit)
    is_train = np.arange(len(both)) < len(train)
    for split, sel in (("train", is_train), ("val", ~is_train)):
        row = res.summary.query("model == 'qhar' and split == @split").iloc[0]
        assert row.n_clip_lo == int((raw[sel] < lo).sum()) and row.n_clip_hi == int((raw[sel] > hi).sum())
        assert row.n_clip_lo + row.n_clip_hi > 50
    q = res.preds.query("model == 'qhar'")["b"].dropna()
    assert q.min() >= lo - 1e-12 and q.max() <= hi + 1e-12


# ------------------------------------------------------------------------------------- the contract
def test_contract_columns_dtypes_keys_and_clipping(built, tables):
    train, val = tables
    p = built.preds
    B.validate_contract(p)
    assert tuple(p.columns) == B.CONTRACT_COLUMNS == (
        "symbol", "bar_id", "close_time", "horizon", "level", "model", "seed", "b", "split")
    assert len(p) == (len(train) + len(val)) * len(HORIZONS) * len(LEVELS) * 2
    assert set(p["model"]) == {"ewma", "qhar"} and set(p["horizon"]) == set(HORIZONS)
    assert set(np.round(p["level"], 6)) == set(LEVELS) and set(p["split"]) == {"train", "val"}
    assert (p["seed"] == 0).all() and p["bar_id"].dtype == np.int64 and p["horizon"].dtype == np.int64
    assert pd.api.types.is_datetime64_any_dtype(p["close_time"]) and str(p["close_time"].dt.tz) == "UTC"
    one = p[(p["model"] == "ewma") & (p["horizon"] == 12) & (np.isclose(p["level"], 0.9))]
    keys = pd.concat([train, val])[["symbol", "bar_id"]]
    assert len(one) == len(keys) and set(map(tuple, one[["symbol", "bar_id"]].to_numpy())) == set(map(tuple, keys.to_numpy()))
    assert one.groupby("split").size().to_dict() == {"train": len(train), "val": len(val)}
    for h in HORIZONS:                                                   # b lies inside the recorded clip range
        lo, hi = built.info["clip"][str(h)]["lo"], built.info["clip"][str(h)]["hi"]
        b = p.loc[p["horizon"] == h, "b"].dropna()
        assert b.min() >= lo and b.max() <= hi
    both = pd.concat([train, val], ignore_index=True)
    fin = B.finite_feature_mask(both)                                    # NaN b exactly where features are non-finite
    for model in ("ewma", "qhar"):                                       # (EWMA also during its burn-in)
        sub = p[(p["model"] == model) & (p["horizon"] == 72) & np.isclose(p["level"], 0.95)].reset_index(drop=True)
        assert not np.isfinite(sub["b"].to_numpy()[~fin]).any()
        assert np.isfinite(sub["b"].to_numpy()[fin]).mean() > (0.9 if model == "ewma" else 1.0) - 1e-12
    q90 = p[(p["model"] == "ewma") & (p["horizon"] == 72) & np.isclose(p["level"], 0.9)]["b"].to_numpy()
    q95 = p[(p["model"] == "ewma") & (p["horizon"] == 72) & np.isclose(p["level"], 0.95)]["b"].to_numpy()
    assert np.nanmin(q95 - q90) > 0                                      # higher multiplier -> higher bound


def test_validate_contract_rejects_violations(built):
    p = built.preds.head(50).copy()
    B.validate_contract(p)
    with pytest.raises(ValueError, match="columns"):
        B.validate_contract(p.drop(columns=["seed"]))
    with pytest.raises(ValueError, match="duplicate"):
        B.validate_contract(pd.concat([p, p.head(1)], ignore_index=True))
    with pytest.raises(ValueError, match="not in train/val"):
        B.validate_contract(p.assign(split="test"))
    with pytest.raises(TypeError):
        B.validate_contract(p.assign(horizon=p["horizon"].astype(float)))


def test_summary_reports_exceedance_and_bhat_per_model_horizon_level_split(built):
    s = built.summary
    assert len(s) == 2 * len(HORIZONS) * len(LEVELS) * 2
    assert {"model", "horizon", "level", "split", "n_eval", "exceedance", "b_hat", "n_clip_lo", "n_clip_hi",
            "mean_pinball", "exceedance_by_symbol"} <= set(s.columns)
    assert (s["b_hat"] > 0).all() and ((s["exceedance"] > 0) & (s["exceedance"] < 1)).all()
    ew = s[(s["model"] == "ewma") & (s["split"] == "train")]
    assert (np.abs(ew["exceedance"] - (1 - ew["level"])) < 0.01).all()   # EWMA is calibrated to the target on train
    qh = s[(s["model"] == "qhar") & (s["split"] == "train")]
    assert (np.abs(qh["exceedance"] - (1 - qh["level"])) < 0.02).all()
    row = s[(s["model"] == "qhar") & (s["horizon"] == 72) & (np.isclose(s["level"], 0.95)) & (s["split"] == "val")].iloc[0]
    assert row.n_eval <= row.n_finite_b <= row.n_rows
    assert built.info["crossing"]["qhar_72_0.95_vs_0.9"]["train"] >= 0.0


def test_diagnostics_on_hand_made_arrays():
    b = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 0.0])
    y = np.array([0.5, 2.5, 3.0, 4.0, 9.0, np.nan])
    void = np.array([False, False, False, False, True, False])        # row 4 void (huge error ignored)
    assert B.raw_exceedance(b, y, void) == pytest.approx(1 / 3)       # rows 0,1,2 evaluated: only row 1 exceeds
    assert B.b_hat(b, y, void) == pytest.approx(0.5)
    row = B.base_summary_row(b, y, void, level=0.9, n_clip_lo=2, n_clip_hi=1)
    assert (row["n_rows"], row["n_finite_b"], row["n_eval"], row["n_clip_lo"], row["n_clip_hi"]) == (6, 5, 3, 2, 1)
    expected = np.mean([(1 - 0.9) * (1.0 - 0.5), (0 - 0.9) * (2.0 - 2.5), (1 - 0.9) * (3.0 - 3.0)])
    assert row["mean_pinball"] == pytest.approx(expected)
    assert math.isnan(B.raw_exceedance(np.array([np.nan]), np.array([1.0]), np.array([False])))
    assert math.isnan(B.b_hat(np.array([1.0]), np.array([1.0]), np.array([True])))


# ---------------------------------------------------------------------------------- anti-leakage
def _perturb_val_after(val: pd.DataFrame, cut_bar: int, seed: int) -> pd.DataFrame:
    """Overwrite features and labels of every val row with bar_id > cut_bar by unrelated values."""
    rng = np.random.default_rng(seed)
    out = val.copy()
    late = (out["bar_id"] > cut_bar).to_numpy()
    for col in list(FEATURE_COLUMNS) + [c for h in HORIZONS for c in (f"y_{h}", f"log_y_{h}")]:
        if col in ("hour_of_day", "day_of_week", "n_missing_lookback_7d"):
            continue
        scale = np.nanstd(out[col].to_numpy(dtype=float)) or 1.0
        out.loc[late, col] = out.loc[late, col].to_numpy(dtype=float) * rng.uniform(0.2, 5.0, late.sum()) + scale * rng.normal(size=late.sum())
    for h in HORIZONS:
        out.loc[late, f"void_{h}"] = rng.random(late.sum()) < 0.3
    out.loc[late, "rv_1h"] = np.abs(out.loc[late, "rv_1h"]) + 1e-3     # large hourly RV: EWMA state must move afterwards
    return out


def test_predictions_at_k_ignore_every_val_row_after_k(tables, built):
    train, val = tables
    cut = int(val["bar_id"].quantile(0.5))
    val2 = _perturb_val_after(val, cut, seed=5)
    res2 = B.build_base_predictions(train, val2, ["ewma", "qhar"], HORIZONS, LEVELS)
    # (a) train-fitted parameters are identical (nothing from val enters a fit)
    assert res2.info["ewma"]["multipliers"] == built.info["ewma"]["multipliers"]
    assert res2.info["qhar"]["fits"] == built.info["qhar"]["fits"]
    assert res2.info["clip"] == built.info["clip"] and res2.info["qhar"]["standardisation"] == built.info["qhar"]["standardisation"]
    # (b) every prediction on train, and on val rows at or before the cut, is bit-identical
    a, b = built.preds, res2.preds
    assert a[["symbol", "bar_id", "horizon", "level", "model"]].equals(b[["symbol", "bar_id", "horizon", "level", "model"]])
    early = ((a["split"] == "train") | (a["bar_id"] <= cut)).to_numpy()
    np.testing.assert_array_equal(a["b"].to_numpy()[early], b["b"].to_numpy()[early])
    # (c) the perturbation is effective: later EWMA and QHAR predictions did change
    late = ~early
    for model in ("ewma", "qhar"):
        m = late & (a["model"] == model).to_numpy()
        assert not np.allclose(a["b"].to_numpy()[m], b["b"].to_numpy()[m], equal_nan=True)


def test_train_fit_does_not_depend_on_val_labels_at_all(tables):
    train, val = tables
    r1 = B.build_base_predictions(train, val, ["ewma", "qhar"], [72], [0.95])
    garbage = val.copy()
    for h in HORIZONS:
        garbage[f"log_y_{h}"], garbage[f"y_{h}"] = 3.0, 20.0
    r2 = B.build_base_predictions(train, garbage, ["ewma", "qhar"], [72], [0.95])
    np.testing.assert_array_equal(r1.preds["b"].to_numpy(), r2.preds["b"].to_numpy())


def test_train_rows_get_the_same_predictions_with_or_without_val_in_the_ewma_pass(tables):
    train, val = tables
    both = pd.concat([train, val], ignore_index=True)
    np.testing.assert_array_equal(B.ewma_sigma2_table(both)[: len(train)], B.ewma_sigma2_table(train))
    shuffled = both.sample(frac=1.0, random_state=0)                      # row order must not matter
    np.testing.assert_array_equal(B.ewma_sigma2_table(shuffled).reshape(-1)[np.argsort(shuffled.index.to_numpy())],
                                  B.ewma_sigma2_table(both))


def test_val_state_continues_across_the_purge_hole(tables):
    """The val EWMA is warm: the first val origin already has a finite estimate that depends on train history."""
    train, val = tables
    both = pd.concat([train, val], ignore_index=True)
    sig = B.ewma_sigma2_table(both)[len(train):]
    first_val = val.groupby("symbol")["bar_id"].idxmin().to_numpy()
    assert np.isfinite(sig[first_val]).all()
    cold = B.ewma_sigma2_table(val)[first_val]
    assert np.isnan(cold).all()                                           # alone, val would still be in burn-in


# ----------------------------------------------------------------------------------- quick subset
def test_subsample_fit_mask_is_seeded_and_finite_feature_only(tables):
    train, _ = tables
    m1, m2, m3 = (B.subsample_fit_mask(train, 700, s) for s in (1, 1, 2))
    assert m1.sum() == 700 and (m1 == m2).all() and (m1 != m3).any()
    assert B.finite_feature_mask(train)[m1].all()
    assert B.subsample_fit_mask(train, 10**9, 0).sum() == B.finite_feature_mask(train).sum()


def test_quick_fit_runs_and_keeps_the_contract(tables):
    train, val = tables
    mask = B.subsample_fit_mask(train, 900, seed=0)
    res = B.build_base_predictions(train, val, ["ewma", "qhar"], [12, 288], [0.9], fit_mask=mask)
    assert res.info["fit_rows_restricted"] is True and len(res.preds) == (len(train) + len(val)) * 2 * 2
    B.validate_contract(res.preds)
    assert res.info["qhar"]["fits"]["12_0.9"]["n_fit"] <= 900


def test_unknown_model_and_bad_split_labels_are_rejected(tables):
    train, val = tables
    with pytest.raises(ValueError, match="unknown models"):
        B.build_base_predictions(train, val, ["tcn"], [12], [0.9])
    with pytest.raises(ValueError, match="split"):
        B.build_base_predictions(train, val.assign(split="train"), ["ewma"], [12], [0.9])


# ----------------------------------------------------------------------------------------- the script
@pytest.fixture()
def data_dir(tables, tmp_path):
    train, val = tables
    d = tmp_path / "data" / "processed"
    d.mkdir(parents=True)
    train.to_parquet(d / "train.parquet", index=False)
    val.to_parquet(d / "val.parquet", index=False)
    return d


def test_script_writes_contract_parquet_meta_and_never_overwrites(data_dir, tmp_path, capsys):
    mod = _load_script()
    out = tmp_path / "results"
    argv = ["--config", str(ROOT / "configs" / "base.yaml"), "--data", str(data_dir), "--out", str(out),
            "--models", "ewma", "qhar", "--quick", "--quick-rows", "800", "--seed", "3"]
    assert mod.main(argv) == 0
    assert mod.main(argv) == 0                                           # same seed, same second: a fresh directory
    runs = sorted(p for p in out.iterdir())
    assert len(runs) == 2 and all(r.name.startswith("fit_bases_") and r.name.endswith("_quick") or "_quick_" in r.name for r in runs)
    run = runs[0]
    assert sorted(p.name for p in run.iterdir()) == ["base_preds.parquet", "meta.json", "summary.csv"]
    preds = pd.read_parquet(run / "base_preds.parquet")
    B.validate_contract(preds)
    n_rows = len(pd.read_parquet(data_dir / "train.parquet")) + len(pd.read_parquet(data_dir / "val.parquet"))
    assert len(preds) == n_rows * 3 * 2 * 2 and set(preds["model"]) == {"ewma", "qhar"}
    meta = json.loads((run / "meta.json").read_text())
    for key in ("git_sha", "git_dirty", "config", "seed", "versions", "device", "wall_time_s", "run_id", "quick",
                "clip_ranges", "clip_active_on_val", "summary", "base_info", "inputs", "sealed_test_read", "settings"):
        assert key in meta, key
    assert meta["seed"] == 3 and meta["quick"] is True and meta["device"] == "cpu" and meta["sealed_test_read"] is False
    assert meta["quick_fit_rows"] == 800 and "statsmodels" in meta["versions"] and len(meta["git_sha"]) >= 7
    assert meta["config"]["horizons_bars"] == HORIZONS and set(meta["clip_ranges"]) == {"12", "72", "288"}
    assert len(meta["summary"]) == 2 * 3 * 2 * 2 and {"exceedance", "b_hat", "n_clip_lo", "n_clip_hi"} <= set(meta["summary"][0])
    assert meta["base_info"]["ewma"]["lambda_daily"] == 0.94 and "multipliers" in meta["base_info"]["ewma"]
    printed = capsys.readouterr().out
    assert "exceed" in printed and "B_hat" in printed and "ewma" in printed and "qhar" in printed
    json.loads((run / "meta.json").read_text())                          # strict JSON: no NaN tokens
    assert "NaN" not in (run / "meta.json").read_text()


def test_script_refuses_a_sealed_data_directory(tables, tmp_path, monkeypatch):
    monkeypatch.delenv("EVF_FINAL_EVAL", raising=False)
    train, val = tables
    sealed = tmp_path / "data" / "processed" / "test"
    sealed.mkdir(parents=True)
    train.to_parquet(sealed / "train.parquet", index=False)              # readable: only the guard can stop it
    val.to_parquet(sealed / "val.parquet", index=False)
    mod = _load_script()
    with pytest.raises(SealedDataError):
        mod.main(["--data", str(sealed), "--out", str(tmp_path / "results"), "--models", "ewma", "--quick"])
    assert not (tmp_path / "results").exists() or not any((tmp_path / "results").iterdir())
    with pytest.raises(SealedDataError):
        mod.read_table(tmp_path / "data" / "processed" / "test.parquet")


def test_only_one_reader_and_it_is_guarded():
    """bases.py does no I/O; fit_bases.py has a single parquet read, inside read_table after assert_not_sealed."""
    lib = (ROOT / "src" / "evf" / "bases.py").read_text()
    assert "read_parquet" not in lib and "open(" not in lib and "to_parquet" not in lib
    script = (ROOT / "scripts" / "fit_bases.py").read_text()
    assert script.count("pd.read_parquet") == 1
    reader = script[script.index("def read_table"):script.index("def format_summary")]
    assert reader.index("assert_not_sealed(path)") < reader.index("pd.read_parquet")
    assert "assert_not_sealed(args.config)" in script


# ------------------------------------------------------------------------- real data (cheap, EWMA only)
REAL_TRAIN, REAL_VAL = ROOT / "data" / "processed" / "train.parquet", ROOT / "data" / "processed" / "val.parquet"


@pytest.mark.skipif(not (REAL_TRAIN.exists() and REAL_VAL.exists()), reason="processed data not built")
def test_real_ewma_clip_is_never_active_on_validation():
    """ADR-001 consequence: the b_i clip must not be what sets B_hat on validation (EWMA; QHAR is in meta.json)."""
    mod = _load_script()
    res = B.build_base_predictions(mod.read_table(REAL_TRAIN), mod.read_table(REAL_VAL), ["ewma"], HORIZONS, LEVELS)
    val = res.summary[res.summary["split"] == "val"]
    assert (val["n_clip_lo"] == 0).all() and (val["n_clip_hi"] == 0).all()
    assert (val["n_eval"] > 15_000).all() and (val["b_hat"] > 0).all()
    B.validate_contract(res.preds)
