"""Tests for src/evf/labels.py and src/evf/splits.py on a synthetic canonical bar frame.

The frame follows the data contract (docs/data_notes.md): int64 bar_id index over the full 5-minute grid,
close_time = open_time + 299_999 ms, missing slots with NaN numerics, and returns added by the contract
rule (r_k NaN if bar k or k-1 is missing; x = r**2). data.py is another implementer's file, so the
return rule is re-implemented here rather than imported.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from evf.labels import (
    BAR_DURATION,
    BAR_NS,
    label_names,
    make_labels,
    window_any,
    window_end_close_time,
    window_end_close_times,
    window_sums,
)
from evf.splits import assign_split, parse_splits, purge_crossing

CLOSE_OFFSET = pd.Timedelta(299_999, unit="ms")  # source close_time = open_time + 300_000 ms - 1 ms
BARS_PER_HOUR = 12
BARS_PER_DAY = 288
HORIZONS = [12, 72, 288]
SPLITS = {
    "train": ["2020-01-01", "2022-12-31"],
    "val": ["2023-01-01", "2023-12-31"],
    "test": ["2024-01-01", "2025-12-31"],
}
NUMERIC = ["open", "high", "low", "close", "volume", "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote"]


def add_returns(frame: pd.DataFrame) -> pd.DataFrame:
    """Contract rule: r_k = log(close_k / close_{k-1}), NaN if bar k or k-1 missing; x = r**2."""
    out = frame.copy()
    close = out["close"].to_numpy(dtype=float)
    missing = out["missing"].to_numpy(dtype=bool)
    r = np.full(len(out), np.nan)
    with np.errstate(invalid="ignore"):
        r[1:] = np.log(close[1:] / close[:-1])
    undefined = missing.copy()
    undefined[1:] |= missing[:-1]
    r[undefined] = np.nan
    out["r"] = r
    out["x"] = r**2
    return out


def make_frame(start: str, n_bars: int, missing: tuple[int, ...] = (), seed: int = 0) -> pd.DataFrame:
    """Synthetic canonical bar frame starting at ``start`` (UTC) with ``n_bars`` slots; ``missing`` are bar_ids."""
    rng = np.random.default_rng(seed)
    open_time = pd.date_range(start, periods=n_bars, freq="5min", tz="UTC").as_unit("ns")
    bar_id = open_time.asi8 // BAR_NS
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 1e-3, n_bars)))
    volume = rng.gamma(2.0, 10.0, n_bars)
    frame = pd.DataFrame(
        {
            "open_time": open_time,
            "close_time": open_time + CLOSE_OFFSET,
            "open": close * (1 + rng.normal(0, 1e-4, n_bars)),
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "n_trades": rng.integers(1, 500, n_bars).astype(float),
            "taker_buy_base": volume / 2,
            "taker_buy_quote": volume * close / 2,
        },
        index=pd.Index(bar_id, name="bar_id"),
    )
    is_missing = frame.index.isin(list(missing))
    frame.loc[is_missing, NUMERIC] = np.nan
    frame["missing"] = is_missing
    frame["src_unit"] = np.where(is_missing, "", "ms")
    frame["src_file"] = np.where(is_missing, "", "synthetic.zip")
    return add_returns(frame)


def hourly_origins(frame: pd.DataFrame) -> pd.Index:
    """Last bar of each clock hour (open minute 55)."""
    return frame.index[frame["open_time"].dt.minute == 55]


def brute_force_label(frame: pd.DataFrame, k: int, h: int) -> tuple[float, bool]:
    """(y, void) by explicit slicing of bars k+1 .. k+h; past the end of the frame counts as void."""
    last = int(frame.index[-1])
    if k + h > last:
        return np.nan, True
    window = frame.loc[k + 1 : k + h]
    assert len(window) == h
    void = bool(window["missing"].any())
    y = float(window["x"].sum(skipna=False))
    return (np.nan if void else y), void


@pytest.fixture(scope="module")
def frame_with_gaps() -> pd.DataFrame:
    # 4 days from a midnight start; one 4-bar gap in the middle, one isolated missing bar later
    n = 4 * BARS_PER_DAY
    first = int(pd.Timestamp("2022-06-01", tz="UTC").value // BAR_NS)
    gap = tuple(range(first + 700, first + 704)) + (first + 900,)
    return make_frame("2022-06-01", n, missing=gap, seed=1)


# ---------------------------------------------------------------- (a) labels equal the forward sum, no leakage


def test_labels_match_brute_force_for_all_origins_and_horizons(frame_with_gaps):
    frame = frame_with_gaps
    origins = hourly_origins(frame)
    labels = make_labels(frame, origins, HORIZONS)
    assert labels.index.equals(origins.rename("bar_id"))
    for h in HORIZONS:
        y_name, void_name, log_name = label_names(h)
        assert (y_name, void_name, log_name) == (f"y_{h}", f"void_{h}", f"log_y_{h}")
        assert labels[void_name].dtype == bool
        for k in origins:
            y_ref, void_ref = brute_force_label(frame, int(k), h)
            assert labels.at[k, void_name] == void_ref
            if np.isnan(y_ref):
                assert np.isnan(labels.at[k, y_name]) and np.isnan(labels.at[k, log_name])
            else:
                assert np.isclose(labels.at[k, y_name], y_ref, rtol=1e-12, atol=0.0)
                assert np.isclose(labels.at[k, log_name], np.log(y_ref), rtol=1e-12, atol=0.0)


def test_label_never_includes_origin_bar_but_includes_whole_window(frame_with_gaps):
    frame = frame_with_gaps
    origins = hourly_origins(frame)
    k = int(origins[30])  # a full day of bars before it and a complete 24h window after it
    base = make_labels(frame, [k], HORIZONS)
    assert not base.filter(like="void_").to_numpy().any()

    def perturbed(bar: int) -> pd.DataFrame:
        f = frame.copy()
        f.loc[bar, "x"] = f.loc[bar, "x"] + 1.0
        return make_labels(f, [k], HORIZONS)

    # bar k (the origin) must not matter; neither may any bar before it
    for bar in (k, k - 1, k - BARS_PER_DAY):
        assert perturbed(bar).equals(base)
    for h in HORIZONS:
        y_name, _, log_name = label_names(h)
        # first bar of the window and last bar of the window both enter y_H
        for bar in (k + 1, k + h):
            got = perturbed(bar)
            assert np.isclose(got.at[k, y_name], base.at[k, y_name] + 1.0)
            assert got.at[k, log_name] > base.at[k, log_name]
        # first bar after the window does not
        after = perturbed(k + h + 1)
        assert after.at[k, y_name] == base.at[k, y_name]
        # a perturbation inside a longer window leaves shorter horizons unchanged
        for h_short in [hh for hh in HORIZONS if hh < h]:
            y_short, _, _ = label_names(h_short)
            assert perturbed(k + h).at[k, y_short] == base.at[k, y_short]


# ---------------------------------------------------------------- (b) void iff a missing bar lies in (k, k+H]


def test_void_iff_missing_bar_in_window():
    n = 3 * BARS_PER_DAY
    first = int(pd.Timestamp("2022-09-10", tz="UTC").value // BAR_NS)
    m = first + 500
    frame = make_frame("2022-09-10", n, missing=(m,), seed=2)
    origins = frame.index[: n - BARS_PER_DAY]  # every bar as an origin, all windows inside the frame
    labels = make_labels(frame, origins, HORIZONS)
    for h in HORIZONS:
        y_name, void_name, log_name = label_names(h)
        expected = np.asarray((origins < m) & (m <= origins + h))
        np.testing.assert_array_equal(labels[void_name].to_numpy(), expected)
        assert int(labels[void_name].sum()) == h
        # y is NaN on void windows and finite otherwise, except at the origin that is itself the missing bar:
        # x_{m+1} is undefined there, so y is NaN while void is False (documented in labels.py)
        void = labels[void_name].to_numpy()
        at_missing_origin = np.asarray(origins == m)
        assert np.isnan(labels[y_name].to_numpy()[void]).all()
        assert np.isnan(labels[y_name].to_numpy()[at_missing_origin]).all()
        assert not labels[void_name].to_numpy()[at_missing_origin].any()
        ok = ~void & ~at_missing_origin
        assert np.isfinite(labels[y_name].to_numpy()[ok]).all()
        assert np.isfinite(labels[log_name].to_numpy()[ok]).all()


def test_void_with_multi_bar_gap_and_origin_adjacent_to_gap():
    n = 2 * BARS_PER_DAY
    first = int(pd.Timestamp("2022-03-01", tz="UTC").value // BAR_NS)
    gap = tuple(range(first + 300, first + 310))
    frame = make_frame("2022-03-01", n, missing=gap, seed=3)
    h = 12
    offsets = (287, 288, 299, 309, 310, 320)
    origins = pd.Index([first + o for o in offsets])
    labels = make_labels(frame, origins, [h])
    _, void_name, _ = label_names(h)
    expected = {int(k): any(k < g <= k + h for g in gap) for k in origins}
    # (287, 299] stops one bar short of the gap; (288, 300] touches its first bar; (299, 311] lies inside it;
    # (309, 321] starts right after the last missing bar (the origin itself being missing does not void it)
    assert [expected[first + o] for o in offsets] == [False, True, True, False, False, False]
    assert {int(k): bool(v) for k, v in labels[void_name].items()} == expected


# ---------------------------------------------------------------- (e) window past the end of the data is void


def test_window_past_end_of_data_is_void():
    n = 2 * BARS_PER_DAY
    frame = make_frame("2022-11-01", n, seed=4)
    origins = hourly_origins(frame)
    labels = make_labels(frame, origins, HORIZONS)
    last = int(frame.index[-1])
    for h in HORIZONS:
        y_name, void_name, log_name = label_names(h)
        past_end = np.asarray(origins + h > last)
        assert past_end.sum() == h // BARS_PER_HOUR  # one origin per hour of the tail
        np.testing.assert_array_equal(labels[void_name].to_numpy(), past_end)
        assert np.isnan(labels[y_name].to_numpy()[past_end]).all()
        assert np.isnan(labels[log_name].to_numpy()[past_end]).all()
        assert np.isfinite(labels[y_name].to_numpy()[~past_end]).all()
    # the last origin whose window exactly reaches the final bar is not void
    exact = last - 288
    lab = make_labels(frame, [exact, exact + 1], [288])
    assert lab["void_288"].tolist() == [False, True]
    assert np.isfinite(lab.at[exact, "y_288"]) and np.isnan(lab.at[exact + 1, "y_288"])


def test_horizon_longer_than_frame_is_all_void():
    frame = make_frame("2022-11-01", 50, seed=5)
    labels = make_labels(frame, frame.index, [288])
    assert labels["void_288"].all() and labels["y_288"].isna().all()


# ---------------------------------------------------------------- low-level window helpers and validation


def test_window_helpers_direct():
    vals = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    pos = np.array([0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(window_sums(vals, pos, 2), [np.nan, np.nan, 9.0, 11.0, np.nan, np.nan])
    flags = np.array([False, False, True, False, False, False])
    np.testing.assert_array_equal(window_any(flags, pos, 2), [True, True, False, False, True, True])
    np.testing.assert_array_equal(window_sums(vals, np.array([-1]), 1), [np.nan])
    np.testing.assert_array_equal(window_any(flags, np.array([-1]), 1), [True])


def test_make_labels_validation(frame_with_gaps):
    frame = frame_with_gaps
    origins = hourly_origins(frame)[:3]
    with pytest.raises(ValueError):
        make_labels(frame, origins, [])
    with pytest.raises(ValueError):
        make_labels(frame, origins, [12, 12])
    with pytest.raises(ValueError):
        make_labels(frame, origins, [0])
    with pytest.raises(ValueError):
        make_labels(frame, [int(frame.index[-1]) + 1], [12])
    with pytest.raises(ValueError):
        make_labels(frame, [origins[0], origins[0]], [12])
    with pytest.raises(KeyError):
        make_labels(frame.drop(columns=["x"]), origins, [12])
    with pytest.raises(ValueError):
        make_labels(frame.drop(index=frame.index[5]), origins, [12])
    with pytest.raises(TypeError):
        make_labels(frame.set_index("open_time"), origins, [12])


def test_zero_variance_window_gives_minus_inf_log_not_nan():
    frame = make_frame("2022-11-01", 100, seed=6)
    frame["x"] = 0.0
    labels = make_labels(frame, [int(frame.index[0])], [12])
    assert labels.at[int(frame.index[0]), "y_12"] == 0.0
    assert labels.at[int(frame.index[0]), "log_y_12"] == -np.inf


# ---------------------------------------------------------------- (c) assign_split: inclusive UTC calendar dates


def test_assign_split_boundaries_inclusive_at_midnight_utc():
    times = pd.Series(
        pd.to_datetime(
            [
                "2019-12-31 23:59:59.999",
                "2020-01-01 00:00:00",
                "2022-12-31 23:59:59.999",
                "2023-01-01 00:00:00",
                "2023-12-31 23:59:59.999999",
                "2024-01-01 00:00:00",
                "2025-12-31 23:59:59.999",
                "2026-01-01 00:00:00",
            ],
            format="ISO8601",
        ).tz_localize("UTC"),
        index=[10, 11, 12, 13, 14, 15, 16, 17],
    )
    out = assign_split(times, SPLITS)
    assert out.index.tolist() == times.index.tolist()
    assert out.isna().tolist() == [True, False, False, False, False, False, False, True]
    assert out.dropna().tolist() == ["train", "train", "val", "val", "test", "test"]


def test_assign_split_treats_naive_as_utc_and_converts_other_zones():
    naive = pd.Series(pd.to_datetime(["2022-12-31 23:59:59.999", "2023-01-01 00:00:00"], format="ISO8601"))
    assert assign_split(naive, SPLITS).tolist() == ["train", "val"]
    paris = pd.Series(pd.to_datetime(["2023-01-01 00:30:00"]).tz_localize("Europe/Paris"))  # 2022-12-31 23:30 UTC
    assert assign_split(paris, SPLITS).tolist() == ["train"]
    dti = pd.DatetimeIndex(["2024-06-01", pd.NaT], tz="UTC")
    out = assign_split(dti, SPLITS)
    assert out.iloc[0] == "test" and pd.isna(out.iloc[1])


def test_assign_split_on_frame_close_times():
    frame = make_frame("2022-12-31 22:00", 48, seed=7)  # 22:00 Dec 31 .. 02:00 Jan 1
    out = assign_split(frame["close_time"], SPLITS)
    assert out.index.equals(frame.index)
    # bars whose close_time is 23:59:59.999 or earlier are train; from 00:04:59.999 on they are val
    assert out.iloc[:24].eq("train").all() and out.iloc[24:].eq("val").all()


def test_parse_splits_validation():
    ranges = parse_splits(SPLITS)
    assert ranges["train"] == (pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2023-01-01", tz="UTC"))
    assert parse_splits({"train": [dt.date(2020, 1, 1), dt.date(2020, 12, 31)]})["train"][1] == pd.Timestamp(
        "2021-01-01", tz="UTC"
    )
    with pytest.raises(ValueError):
        parse_splits({"train": ["2020-01-01", "2022-12-31"], "val": ["2022-12-31", "2023-12-31"]})
    with pytest.raises(ValueError):
        parse_splits({"holdout": ["2020-01-01", "2020-12-31"]})
    with pytest.raises(ValueError):
        parse_splits({"train": ["2021-01-01", "2020-12-31"]})
    with pytest.raises(ValueError):
        parse_splits({"train": ["2020-01-01 12:00", "2020-12-31"]})
    with pytest.raises(ValueError):
        parse_splits({"train": ["2020-01-01"]})
    with pytest.raises(ValueError):
        parse_splits({})


# ---------------------------------------------------------------- (d) purge_crossing per horizon and shared mask


@pytest.fixture(scope="module")
def boundary_setup():
    # 2022-12-29 .. 2023-01-03 (6 days): the train/val boundary sits in the middle
    frame = make_frame("2022-12-29", 6 * BARS_PER_DAY, seed=8)
    origins = hourly_origins(frame)
    close = frame.loc[origins, "close_time"]
    split = assign_split(close, SPLITS)
    ends = window_end_close_times(close, HORIZONS)
    return frame, origins, close, split, ends


def test_window_end_close_time_matches_frame(boundary_setup):
    frame, origins, close, _, ends = boundary_setup
    for h in HORIZONS:
        inside = origins + h <= frame.index[-1]
        got = ends[h][inside]
        ref = frame.loc[(origins + h)[inside], "close_time"]
        np.testing.assert_array_equal(got.to_numpy(), ref.to_numpy())
        assert got.index.equals(origins[inside])
        assert (ends[h] - close == h * BAR_DURATION).all()
    assert window_end_close_time(close, 12).equals(ends[12])


def test_purge_crossing_drops_exactly_crossing_origins_per_horizon(boundary_setup):
    _, origins, close, split, ends = boundary_setup
    keep, by_h = purge_crossing(origins, ends, split, SPLITS)
    assert sorted(by_h) == HORIZONS
    assert keep.index.equals(origins.rename("bar_id")) and keep.dtype == bool
    boundary = pd.Timestamp("2023-01-01", tz="UTC")
    for h in HORIZONS:
        mask = by_h[h]
        assert mask.dtype == bool and mask.index.equals(keep.index)
        # brute force: same split for origin and end bar, both assigned
        for k in origins:
            s_o = split.at[k]
            s_e = assign_split(pd.Series([ends[h].at[k]]), SPLITS).iloc[0]
            expected = (not pd.isna(s_o)) and (s_e == s_o)
            assert bool(mask.at[k]) == expected
        # exactly the H/12 train origins whose window reaches past midnight are dropped
        dropped = origins[~mask.to_numpy()]
        assert len(dropped) == h // BARS_PER_HOUR
        assert (split.loc[dropped] == "train").all()
        assert (close.loc[dropped] < boundary).all() and (close.loc[dropped] + h * BAR_DURATION >= boundary).all()
    # the shared mask is the longest horizon's mask and the intersection of all
    assert keep.equals(by_h[max(HORIZONS)].rename("keep"))
    intersection = np.logical_and.reduce([by_h[h].to_numpy() for h in HORIZONS])
    np.testing.assert_array_equal(keep.to_numpy(), intersection)
    # specific origins
    def origin_closing_at(stamp: str) -> int:
        hits = origins[(close == pd.Timestamp(stamp, tz="UTC")).to_numpy()]
        assert len(hits) == 1
        return int(hits[0])

    last_train = origin_closing_at("2022-12-31 23:59:59.999")
    assert not any(by_h[h].at[last_train] for h in HORIZONS)
    one_hour_before = origin_closing_at("2022-12-31 22:59:59.999")
    assert by_h[12].at[one_hour_before] and not by_h[72].at[one_hour_before] and not by_h[288].at[one_hour_before]
    one_day_before = origin_closing_at("2022-12-30 23:59:59.999")
    assert all(by_h[h].at[one_day_before] for h in HORIZONS)
    first_val = origin_closing_at("2023-01-01 00:59:59.999")
    assert all(by_h[h].at[first_val] for h in HORIZONS)


def test_purge_crossing_accepts_dataframe_and_positional_inputs(boundary_setup):
    _, origins, _, split, ends = boundary_setup
    keep_ref, by_ref = purge_crossing(origins, ends, split, SPLITS)
    as_df = pd.DataFrame(ends)
    keep_df, by_df = purge_crossing(origins, as_df, split, SPLITS)
    assert keep_df.equals(keep_ref) and all(by_df[h].equals(by_ref[h]) for h in HORIZONS)
    positional = {h: ends[h].to_numpy() for h in HORIZONS}
    keep_pos, _ = purge_crossing(origins.to_numpy(), positional, split.to_numpy(), SPLITS)
    assert keep_pos.equals(keep_ref)
    # shuffled Series inputs are aligned by index, not position
    perm = np.random.default_rng(0).permutation(len(origins))
    keep_shuf, _ = purge_crossing(origins, {h: ends[h].iloc[perm] for h in HORIZONS}, split.iloc[perm], SPLITS)
    assert keep_shuf.equals(keep_ref)


def test_purge_crossing_drops_origins_without_a_split_and_rejects_misaligned_inputs(boundary_setup):
    _, origins, _, split, ends = boundary_setup
    # origins outside every configured range have no split and are dropped
    outside = make_frame("2019-12-30", 2 * BARS_PER_DAY, seed=9)
    o2 = hourly_origins(outside)
    c2 = outside.loc[o2, "close_time"]
    s2 = assign_split(c2, SPLITS)
    assert s2.isna().all()
    keep2, _ = purge_crossing(o2, window_end_close_times(c2, HORIZONS), s2, SPLITS)
    assert not keep2.any()
    # a test-period origin whose window ends after the configured test range is dropped: origins close at
    # 20:59, 21:59, 22:59, 23:59 on 2025-12-31; only the last one's 1h window ends in 2026
    tail = make_frame("2025-12-31 20:00", 48, seed=10)
    o3 = hourly_origins(tail)
    c3 = tail.loc[o3, "close_time"]
    assert assign_split(c3, SPLITS).eq("test").all()
    keep3, by3 = purge_crossing(o3, window_end_close_times(c3, [12]), assign_split(c3, SPLITS), SPLITS)
    assert by3[12].tolist() == [True, True, True, False] and keep3.equals(by3[12].rename("keep"))
    # misaligned / wrong-length inputs are errors, not silent NaN masks
    with pytest.raises(ValueError):
        purge_crossing(origins, ends, split.iloc[:-1], SPLITS)
    with pytest.raises(ValueError):
        purge_crossing(origins, ends, split.to_numpy()[:-1], SPLITS)
    with pytest.raises(ValueError):
        purge_crossing(origins, {12: ends[12].iloc[:-1]}, split, SPLITS)
    with pytest.raises(ValueError):
        purge_crossing(origins, {}, split, SPLITS)
    with pytest.raises(ValueError):
        purge_crossing(origins, {0: ends[12]}, split, SPLITS)
