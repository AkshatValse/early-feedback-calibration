"""Tests for evf.features on a synthetic canonical bar frame (no dependence on evf.data)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from evf.features import (
    BAR_NS,
    DEFAULT_MAX_MISSING_FRAC,
    FEATURE_COLUMNS,
    UNSCALED_COLUMNS,
    WINDOW_BARS,
    apply_scaler,
    compute_returns,
    fit_scaler,
    issue_times,
    make_features,
    origin_ids,
    resolve_feature_cfg,
    trailing_sum,
)

REPO = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((REPO / "configs" / "base.yaml").read_text())
STRIDE = int(CFG["origin_stride_bars"])

START_BAR_ID = 1_672_531_200 // 300          # 2023-01-01 00:00 UTC (a Sunday); START_BAR_ID % 12 == 0
N_BARS = 32 * WINDOW_BARS["24h"]              # 32 days > 22-day HAR lookback
NUMERIC = ["open", "high", "low", "close", "volume", "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote"]
# gaps: a single bar, a 4-bar halt (5 NaN increments: tolerated at 2% of 288) and a 5-bar halt (6: not)
GAPS = [3000, 4000, 4001, 4002, 4003, 5000, 5001, 5002, 5003, 5004]


def make_frame(n_bars: int = N_BARS, seed: int = 0, missing_slots=()) -> pd.DataFrame:
    """Canonical bar frame per the data contract, built directly (full grid, NaN numerics on missing rows)."""
    rng = np.random.default_rng(seed)
    bar_id = START_BAR_ID + np.arange(n_bars, dtype=np.int64)
    open_time = pd.to_datetime(bar_id * BAR_NS, unit="ns", utc=True)
    close_time = open_time + pd.Timedelta(minutes=5) - pd.Timedelta(milliseconds=1)
    r = rng.standard_t(5, n_bars) * 1e-3
    close = 20_000.0 * np.exp(np.cumsum(r))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 1e-3, n_bars))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 1e-3, n_bars))
    volume = rng.lognormal(3.0, 0.5, n_bars)
    frame = pd.DataFrame({
        "open_time": open_time, "close_time": close_time,
        "open": open_, "high": high, "low": low, "close": close, "volume": volume,
        "quote_volume": volume * close, "n_trades": rng.integers(100, 5000, n_bars).astype(float),
        "taker_buy_base": volume * rng.uniform(0.3, 0.7, n_bars),
        "taker_buy_quote": volume * close * rng.uniform(0.3, 0.7, n_bars),
    }, index=pd.Index(bar_id, name="bar_id"))
    missing = np.zeros(n_bars, dtype=bool)
    missing[list(missing_slots)] = True
    frame["missing"] = missing
    frame.loc[missing, NUMERIC] = np.nan
    frame["src_unit"] = np.where(missing, "", "ms")
    frame["src_file"] = np.where(missing, "", "BTCUSDT-5m-2023-01-01.zip")
    return frame


def ref_x(frame: pd.DataFrame) -> np.ndarray:
    """Independent loop-based x_k = (log close_k / close_{k-1})^2, NaN if bar k or k-1 is missing."""
    close = frame["close"].to_numpy(dtype=float)
    miss = frame["missing"].to_numpy(dtype=bool)
    r = np.full(len(close), np.nan)
    for i in range(1, len(close)):
        if not miss[i] and not miss[i - 1]:
            r[i] = np.log(close[i] / close[i - 1])
    return r * r


def ref_window_sum(x: np.ndarray, p: int, n: int, max_frac: float) -> float:
    w = x[p - n + 1: p + 1]
    if p - n + 1 < 0 or np.isnan(w).sum() > max_frac * n:
        return np.nan
    return float(np.nansum(w))


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_frame(missing_slots=GAPS)


@pytest.fixture(scope="module")
def feats(frame) -> pd.DataFrame:
    return make_features(frame, CFG)


def pos(frame: pd.DataFrame, bar_id: int) -> int:
    return int(frame.index.get_loc(bar_id))


# ---------------------------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------------------------
def test_origins_are_last_bar_of_each_clock_hour(frame, feats):
    expected = frame.index[(frame.index.to_numpy() + 1) % STRIDE == 0]
    assert feats.index.equals(pd.Index(expected, name="bar_id"))
    assert feats.index.name == "bar_id"
    t = issue_times(feats.index)
    assert (t.minute == 0).all() and (t.second == 0).all()
    assert origin_ids(frame.index, STRIDE).equals(feats.index)


def test_columns_and_dtypes(feats):
    assert list(feats.columns) == list(FEATURE_COLUMNS)
    for c in FEATURE_COLUMNS:
        if c in ("hour_of_day", "day_of_week", "n_missing_lookback_7d"):
            assert feats[c].dtype == np.int64, c
        else:
            assert feats[c].dtype == np.float64, c
    assert feats["hour_of_day"].between(0, 23).all()
    assert feats["day_of_week"].between(0, 6).all()


def test_make_features_accepts_cfg_none_and_base_yaml(frame):
    a = make_features(frame, None)
    b = make_features(frame, CFG)
    pd.testing.assert_frame_equal(a, b)


def test_input_frame_not_mutated(frame):
    before = frame.copy()
    make_features(frame, CFG)
    pd.testing.assert_frame_equal(frame, before)


def test_validation_errors(frame):
    with pytest.raises(ValueError, match="full grid"):
        make_features(frame.drop(index=frame.index[100]), CFG)
    with pytest.raises(ValueError, match="required columns"):
        make_features(frame.drop(columns=["volume"]), CFG)
    with pytest.raises(ValueError, match="origin"):
        make_features(frame, CFG, origins=[frame.index[-1] + 5])
    with pytest.raises(ValueError, match="int64 bar_id"):
        make_features(frame.set_index("open_time"), CFG)


def test_explicit_origins(frame, feats):
    sub = feats.index[[5, 50, 500]]
    got = make_features(frame, CFG, origins=sub)
    pd.testing.assert_frame_equal(got, feats.loc[sub])


# ---------------------------------------------------------------------------------------------
# (c) rv_1h and the other 1h features against hand computation
# ---------------------------------------------------------------------------------------------
def test_compute_returns_matches_reference(frame):
    r, x = compute_returns(frame)
    np.testing.assert_allclose(x.to_numpy(), ref_x(frame), rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(r.to_numpy() ** 2, x.to_numpy(), rtol=1e-12, equal_nan=True)


def test_rv_1h_is_sum_of_x_over_k_minus_11_to_k(frame, feats):
    x = ref_x(frame)
    n = WINDOW_BARS["1h"]
    for k in feats.index:
        p = pos(frame, k)
        expected = ref_window_sum(x, p, n, 0.0)
        got = feats.at[k, "rv_1h"]
        if np.isnan(expected):
            assert np.isnan(got), k
        else:
            assert got == pytest.approx(expected, rel=1e-12), k
            assert feats.at[k, "log_rv_1h"] == pytest.approx(np.log(expected), rel=1e-12)
    assert feats["rv_1h"].notna().sum() > 0.9 * len(feats)


def test_ret_absret_logvol_1h_hand_computation(frame, feats):
    close = frame["close"].to_numpy(dtype=float)
    vol = frame["volume"].to_numpy(dtype=float)
    miss = frame["missing"].to_numpy()
    n = WINDOW_BARS["1h"]
    checked = 0
    for k in feats.index[20:200]:
        p = pos(frame, k)
        if miss[p - n: p + 1].any():  # bar p-12 missing voids r_{p-11}
            assert np.isnan(feats.at[k, "ret_1h"]) and np.isnan(feats.at[k, "logvol_1h"])
            continue
        ret = np.log(close[p] / close[p - n])  # telescoping sum of 12 log returns
        assert feats.at[k, "ret_1h"] == pytest.approx(ret, rel=1e-9, abs=1e-15)
        assert feats.at[k, "absret_1h"] == pytest.approx(abs(ret), rel=1e-9, abs=1e-15)
        assert feats.at[k, "logvol_1h"] == pytest.approx(np.log(vol[p - n + 1: p + 1].sum()), rel=1e-12)
        checked += 1
    assert checked > 100


# ---------------------------------------------------------------------------------------------
# (f) HAR components
# ---------------------------------------------------------------------------------------------
def test_har_components_hand_computation_clean_window():
    frame = make_frame(seed=7)  # no gaps
    feats = make_features(frame, CFG)
    x = ref_x(frame)
    k = feats.index[-1]
    p = pos(frame, k)
    assert p == N_BARS - 1 and not np.isnan(x[p - WINDOW_BARS["22d"] + 1: p + 1]).any()
    daily = [x[p - 288 * (j + 1) + 1: p - 288 * j + 1].sum() for j in range(22)]
    assert feats.at[k, "har_d"] == pytest.approx(daily[0], rel=1e-12)
    assert feats.at[k, "har_w"] == pytest.approx(np.mean(daily[:5]), rel=1e-12)
    assert feats.at[k, "har_m"] == pytest.approx(np.mean(daily[:22]), rel=1e-12)
    assert feats.at[k, "har_d"] == feats.at[k, "rv_24h"]
    assert feats.at[k, "har_w"] == pytest.approx(x[p - 1439: p + 1].sum() / 5, rel=1e-12)
    assert feats.at[k, "har_m"] == pytest.approx(x[p - 6335: p + 1].sum() / 22, rel=1e-12)


def test_har_components_with_tolerated_gaps(frame, feats):
    x = ref_x(frame)
    p = WINDOW_BARS["22d"] - 1          # first origin with a full 22-day lookback; window covers all GAPS
    k = frame.index[p]
    assert k in feats.index
    w = x[: p + 1]
    assert np.isnan(w).sum() == 1 + 2 + 5 + 6  # x[0] + the three halts
    assert feats.at[k, "har_m"] == pytest.approx(np.nansum(w) / 22, rel=1e-12)
    assert feats.at[k, "har_w"] == pytest.approx(np.nansum(x[p - 1439: p + 1]) / 5, rel=1e-12)
    assert feats.at[k, "har_d"] == pytest.approx(np.nansum(x[p - 287: p + 1]), rel=1e-12)
    assert np.isnan(feats.at[frame.index[p - STRIDE], "har_m"])  # one origin earlier: incomplete lookback


# ---------------------------------------------------------------------------------------------
# (d) NaN policy
# ---------------------------------------------------------------------------------------------
def test_nan_policy_short_windows_void_on_any_missing_increment(frame, feats):
    at = lambda p, c: feats.at[frame.index[p], c]
    # single missing bar at 3000 -> x NaN at 3000 and 3001
    assert np.isnan(at(3011, "rv_1h")) and np.isnan(at(3011, "log_rv_1h"))
    assert np.isfinite(at(2999, "rv_1h")) and np.isfinite(at(3023, "rv_1h"))
    assert np.isnan(at(3071, "rv_6h")) and np.isfinite(at(3083, "rv_6h"))
    assert np.isnan(at(3011, "ret_1h")) and np.isnan(at(3011, "logvol_1h"))
    assert np.isfinite(at(3023, "ret_1h")) and np.isfinite(at(3023, "logvol_1h"))


def test_nan_policy_long_windows_tolerate_two_percent(frame, feats):
    at = lambda p, c: feats.at[frame.index[p], c]
    assert DEFAULT_MAX_MISSING_FRAC["24h"] * WINDOW_BARS["24h"] == pytest.approx(5.76)
    assert np.isfinite(at(3011, "rv_24h"))            # 2 NaN increments
    assert np.isfinite(at(4007, "rv_24h"))            # 4-bar halt: 5 NaN increments
    assert np.isnan(at(5015, "rv_24h"))               # 5-bar halt: 6 NaN increments > 5.76
    assert np.isnan(at(5279, "rv_24h"))               # window 4992..5279 holds all 6 NaN increments
    assert np.isfinite(at(5303, "rv_24h"))            # window 5016..5303 is clean


def test_nan_policy_partial_overlap_counts_only_increments_in_window(frame, feats):
    x = ref_x(frame)
    # window at p=5291 is 5004..5291: NaN increments at 5004 and 5005 only -> 2 <= 5.76 -> finite
    p = 5291
    assert np.isnan(x[p - 287: p + 1]).sum() == 2
    assert feats.at[frame.index[p], "rv_24h"] == pytest.approx(np.nansum(x[p - 287: p + 1]), rel=1e-12)
    # window at p=5003 (origin bar itself missing) is 4716..5003: NaN at 5000..5003 -> 4 -> finite
    p = 5003
    assert frame["missing"].iloc[p] and np.isnan(x[p - 287: p + 1]).sum() == 4
    assert feats.at[frame.index[p], "rv_24h"] == pytest.approx(np.nansum(x[p - 287: p + 1]), rel=1e-12)
    assert np.isnan(feats.at[frame.index[p], "rv_1h"])  # the short window at a missing origin is void


def test_incomplete_lookback_is_nan(frame, feats):
    at = lambda p, c: feats.at[frame.index[p], c]
    assert np.isnan(at(11, "rv_1h"))       # window 0..11 contains x[0] = NaN (no previous close)
    assert np.isfinite(at(23, "rv_1h"))
    assert np.isnan(at(2003, "rv_7d"))     # lookback extends before the frame
    assert np.isfinite(at(2015, "rv_7d"))  # window 0..2015: 1 NaN of 2016 tolerated
    assert np.isnan(at(6323, "har_m")) and np.isfinite(at(6335, "har_m"))


def test_n_missing_lookback_7d(frame, feats):
    at = lambda p: int(feats.at[frame.index[p], "n_missing_lookback_7d"])
    w = WINDOW_BARS["7d"]
    assert at(11) == w - 12                 # pre-frame bars count as unavailable
    assert at(w - 1) == 0
    assert at(3011) == 1
    assert at(5015) == 10                   # all gaps inside 3000..5015
    assert at(3000 + w - 1) == 10 and at(3000 + w + 11) == 9
    assert feats["n_missing_lookback_7d"].iloc[-1] == 0


def test_trailing_sum_small_series():
    s = pd.Series([1.0, np.nan, 3.0, 4.0, np.nan, 6.0])
    strict = trailing_sum(s, 2, 0.0).tolist()
    assert np.isnan(strict[0]) and np.isnan(strict[1]) and np.isnan(strict[2])
    assert strict[3] == 7.0 and np.isnan(strict[4]) and np.isnan(strict[5])
    loose = trailing_sum(s, 2, 0.5).tolist()
    assert np.isnan(loose[0]) and loose[1:] == [1.0, 3.0, 7.0, 4.0, 6.0]
    with pytest.raises(ValueError):
        trailing_sum(s, 0, 0.0)


# ---------------------------------------------------------------------------------------------
# (a) leakage and (b) shift invariance
# ---------------------------------------------------------------------------------------------
def test_leakage_future_bars_do_not_change_past_features(frame, feats):
    rng = np.random.default_rng(2024)
    origins = feats.index
    for k in [origins[12], origins[250], origins[len(origins) // 2], origins[-30], origins[-2]]:
        pert = frame.copy()
        fut = pert.index > k
        assert fut.sum() > 0
        for c in NUMERIC:
            pert.loc[fut, c] = rng.uniform(1.0, 1e5, int(fut.sum()))
        pert.loc[fut, "missing"] = ~pert.loc[fut, "missing"].to_numpy()
        pert.loc[fut, "src_unit"] = "us"
        pert.loc[fut, "src_file"] = "perturbed.zip"
        got = make_features(pert, CFG)
        past = feats.index <= k
        pd.testing.assert_frame_equal(got.loc[past], feats.loc[past])
        # and the future rows really did change, so the comparison above is not vacuous
        assert not got.loc[~past, "rv_1h"].equals(feats.loc[~past, "rv_1h"])


def test_shift_prefix_equals_full_frame(frame, feats):
    origins = feats.index
    for k in [origins[0], origins[100], origins[len(origins) // 2], origins[-1]]:
        prefix = make_features(frame.loc[:k], CFG)
        assert prefix.index[-1] == k
        pd.testing.assert_frame_equal(prefix, feats.loc[feats.index <= k])


# ---------------------------------------------------------------------------------------------
# clock features
# ---------------------------------------------------------------------------------------------
def test_clock_features_from_issue_time(frame, feats):
    at = lambda p, c: int(feats.at[frame.index[p], c])
    assert at(11, "hour_of_day") == 1 and at(11, "day_of_week") == 6       # 2023-01-01 01:00 UTC, Sunday
    assert at(275, "hour_of_day") == 23 and at(275, "day_of_week") == 6
    assert at(287, "hour_of_day") == 0 and at(287, "day_of_week") == 0     # 2023-01-02 00:00 UTC, Monday
    t = issue_times(feats.index)
    assert (feats["hour_of_day"].to_numpy() == t.hour.to_numpy()).all()
    assert (feats["day_of_week"].to_numpy() == t.dayofweek.to_numpy()).all()


# ---------------------------------------------------------------------------------------------
# (e) scaler
# ---------------------------------------------------------------------------------------------
def test_fit_scaler_uses_masked_rows_only(feats):
    half = feats.index[len(feats) // 2]
    mask = feats.index < half
    sc = fit_scaler(feats, mask)
    assert set(sc["columns"]) == set(FEATURE_COLUMNS) - set(UNSCALED_COLUMNS)
    assert sc["n_rows"] == int(mask.sum())
    assert feats.loc[mask, "har_m"].isna().all()  # 22-day lookback never completes in the first half
    for c in sc["columns"]:
        v = feats.loc[mask, c].to_numpy(dtype=float)
        fin = v[np.isfinite(v)]
        assert sc["n_finite"][c] == fin.size
        if fin.size == 0:
            assert sc["mean"][c] == 0.0 and sc["std"][c] == 1.0
            continue
        assert sc["mean"][c] == pytest.approx(fin.mean(), rel=1e-12)
        std = fin.std(ddof=0)
        assert sc["std"][c] == pytest.approx(std if std > 0 else 1.0, rel=1e-12)
    # perturbing unmasked rows leaves the scaler unchanged
    other = feats.copy()
    float_cols = [c for c in sc["columns"] if other[c].dtype == np.float64]
    other.loc[~mask, float_cols] = other.loc[~mask, float_cols] * 7.0 + 3.0
    other.loc[~mask, "n_missing_lookback_7d"] = 99
    assert fit_scaler(other, mask) == sc
    # mask as an index-aligned Series gives the same result; JSON-serialisable for run logging
    assert fit_scaler(feats, pd.Series(mask, index=feats.index)) == sc
    json.dumps(sc)


def test_apply_scaler_leaves_clock_columns_untouched(feats):
    mask = feats.index < feats.index[len(feats) // 2]
    sc = fit_scaler(feats, mask)
    scaled = apply_scaler(feats, sc)
    assert list(scaled.columns) == list(feats.columns)
    for c in UNSCALED_COLUMNS:
        assert scaled[c].dtype == np.int64
        assert (scaled[c].to_numpy() == feats[c].to_numpy()).all()
    for c in sc["columns"]:
        v = scaled.loc[mask, c].to_numpy(dtype=float)
        fin = v[np.isfinite(v)]
        if fin.size > 0 and fin.std(ddof=0) > 0:
            assert fin.mean() == pytest.approx(0.0, abs=1e-9)
            assert fin.std(ddof=0) == pytest.approx(1.0, rel=1e-9)
        np.testing.assert_array_equal(np.isnan(v), np.isnan(feats.loc[mask, c].to_numpy(dtype=float)))
    pd.testing.assert_frame_equal(feats, feats.copy())  # input untouched


def test_scaler_edge_cases(feats):
    mask = np.ones(len(feats), dtype=bool)
    clean = make_features(make_frame(n_bars=3000), None)  # no gaps: n_missing_lookback_7d == 0 past warm-up
    sc = fit_scaler(clean, clean.index >= clean.index[WINDOW_BARS["7d"] // STRIDE + 1])
    assert sc["std"]["n_missing_lookback_7d"] == 1.0 and sc["mean"]["n_missing_lookback_7d"] == 0.0
    with pytest.raises(ValueError, match="no statistics"):
        apply_scaler(feats.assign(extra=1.0), fit_scaler(feats, mask))
    with pytest.raises(ValueError):
        fit_scaler(feats, mask[:-1])


# ---------------------------------------------------------------------------------------------
# config and contract hooks
# ---------------------------------------------------------------------------------------------
def test_resolve_feature_cfg():
    base = resolve_feature_cfg(CFG)
    assert base["origin_stride_bars"] == 12
    assert base["max_missing_frac"] == DEFAULT_MAX_MISSING_FRAC
    assert resolve_feature_cfg(None)["max_missing_frac"]["1h"] == 0.0
    flat = resolve_feature_cfg({"max_missing_frac": 0.1})["max_missing_frac"]
    assert set(flat.values()) == {0.1}
    nested = resolve_feature_cfg({"origin_stride_bars": 12, "features": {"max_missing_frac": {"1h": 0.5}}})
    assert nested["max_missing_frac"]["1h"] == 0.5 and nested["max_missing_frac"]["24h"] == 0.02
    with pytest.raises(ValueError, match="unknown"):
        resolve_feature_cfg({"max_missing_frac": {"3h": 0.1}})
    with pytest.raises(ValueError):
        resolve_feature_cfg({"max_missing_frac": 1.5})
    with pytest.raises(NotImplementedError):
        resolve_feature_cfg({"bar_minutes": 1})


def test_max_missing_frac_override_changes_policy(frame, feats):
    loose = make_features(frame, {**CFG, "max_missing_frac": {"1h": 0.5}})
    k = frame.index[3011]
    assert np.isnan(feats.at[k, "rv_1h"]) and np.isfinite(loose.at[k, "rv_1h"])


def test_precomputed_r_and_x_columns_are_used(frame, feats):
    r, x = compute_returns(frame)
    with_cols = frame.assign(r=r, x=2.0 * x)
    got = make_features(with_cols, CFG)
    for c in ("rv_1h", "rv_6h", "rv_24h", "rv_7d", "har_d", "har_w", "har_m"):
        np.testing.assert_allclose(got[c].to_numpy(), 2.0 * feats[c].to_numpy(), rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(got["ret_1h"].to_numpy(), feats["ret_1h"].to_numpy(), rtol=1e-12, equal_nan=True)
