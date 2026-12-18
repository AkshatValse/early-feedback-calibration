"""Tests for evf.metrics on synthetic inputs with hand-computed answers."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import evf.metrics as M
from evf.calibration import run_series, window_feasibility

STRIDE, H = 12, 72


# ------------------------------------------------------------------------------------ helpers
def toy_fc(err, c=None, regime=None, log_upper=None, y=None, theta=None, base=None, detect=None,
           void=None, y_known=None, oracle=None, stride=STRIDE, horizon=H):
    """fc table with origins stride, 2*stride, ...; defaults: theta = 0, base = 0, c = 0, log_upper = c,
    y chosen so that err is consistent with y > u (y = 2u on a miss, u/2 on a cover)."""
    err = np.asarray(err, dtype=float)
    n = err.shape[0]
    issue = np.arange(1, n + 1) * stride
    c = np.zeros(n) if c is None else np.asarray(c, dtype=float)
    theta = np.zeros(n) if theta is None else np.asarray(theta, dtype=float)
    base = np.zeros(n) if base is None else np.asarray(base, dtype=float)
    lu = base + theta + c if log_upper is None else np.asarray(log_upper, dtype=float)
    void = np.zeros(n, dtype=bool) if void is None else np.asarray(void, dtype=bool)
    if y is None:
        y = np.where(err == 1, 2.0 * np.exp(lu), 0.5 * np.exp(lu))
    y = np.asarray(y, dtype=float).copy()
    err = err.copy()
    err[void] = np.nan
    y[void] = np.nan
    y_known = ~np.isnan(y) if y_known is None else np.asarray(y_known, dtype=bool)
    fc = pd.DataFrame({
        "issue_bar": issue, "end_bar": issue + horizon, "base_log_upper": base, "theta": theta,
        "correction": c, "log_upper": lu, "y": y, "err": err, "void": void, "y_known": y_known,
        "detect_bar": np.full(n, np.nan) if detect is None else np.asarray(detect, dtype=float),
        "regime": np.full(n, "calm", dtype=object) if regime is None else np.asarray(regime, dtype=object),
    })
    if oracle is not None:
        fc["oracle_log_upper"] = np.asarray(oracle, dtype=float)
    return fc


def events_at(*pairs):
    return pd.DataFrame([{"bar": b, "kind": k} for b, k in pairs])


# ------------------------------------------------------------------------- exceedance / width
def test_exceedance_three_misses_in_thirty():
    err = np.zeros(30)
    err[[3, 11, 27]] = 1
    assert M.exceedance(toy_fc(err)) == pytest.approx(0.1)


def test_exceedance_excludes_void_and_counts_certain_misses():
    err = np.zeros(35)
    err[[3, 11, 27]] = 1
    void = np.zeros(35, dtype=bool)
    void[30:] = True                       # 5 voids: excluded
    fc = toy_fc(err, void=void)
    assert M.exceedance(fc) == pytest.approx(0.1)
    # a certain miss with unknown Y (ADR-003) counts in exceedance but not in the quantile score
    fc.loc[3, "y"] = np.nan
    fc.loc[3, "y_known"] = False
    assert M.exceedance(fc) == pytest.approx(0.1)
    s = M.pinball_scores(fc, 0.9)
    assert np.isnan(s[3]) and np.isnan(s[30:]).all() and np.sum(~np.isnan(s)) == 29


def test_exceedance_by_regime():
    err = np.array([1, 0, 0, 0, 1, 1, 0, 0])
    reg = ["a", "a", "a", "a", "b", "b", "b", "b"]
    t = M.exceedance_by(toy_fc(err, regime=reg))
    assert t.loc["a", "exceedance"] == pytest.approx(0.25)
    assert t.loc["b", "exceedance"] == pytest.approx(0.5)
    assert t.loc["a", "n"] == 4


def test_mean_log_width_and_by_regime():
    fc = toy_fc([0, 0, 0, 0], log_upper=[1.0, 3.0, 5.0, 7.0], regime=["a", "a", "b", "b"])
    assert M.mean_log_width(fc) == pytest.approx(4.0)
    t = M.mean_log_width_by(fc)
    assert t.loc["a", "mean_log_width"] == pytest.approx(2.0)
    assert t.loc["b", "mean_log_width"] == pytest.approx(6.0)


def test_matched_coverage_width_interpolates_along_eta_sweep():
    rows = pd.DataFrame({"eta": [0.01, 0.02, 0.05], "exceedance": [0.08, 0.10, 0.12],
                         "mean_log_width": [3.0, 2.0, 1.0]})
    assert M.matched_coverage_width(rows, 0.10) == pytest.approx(2.0)          # exact node
    assert M.matched_coverage_width(rows, 0.09) == pytest.approx(2.5)          # halfway on segment 1
    assert M.matched_coverage_width(rows, 0.115) == pytest.approx(1.25)        # 3/4 along segment 2
    assert np.isnan(M.matched_coverage_width(rows, 0.05))                       # outside the sweep
    assert np.isnan(M.matched_coverage_width(rows, 0.20))
    assert M.matched_coverage_width(rows, 0.08) == pytest.approx(3.0)          # the end points count
    # rows are not required to be sorted; a list of dicts works; duplicate etas (seeds) are averaged
    shuffled = rows.iloc[[2, 0, 1]].to_dict("records")
    assert M.matched_coverage_width(shuffled, 0.09) == pytest.approx(2.5)
    seeds = pd.concat([rows, rows.assign(exceedance=rows["exceedance"] + 0.02, mean_log_width=rows["mean_log_width"] - 1.0)])
    # per-eta means: exceedance [0.09, 0.11, 0.13], width [2.5, 1.5, 0.5]
    assert M.matched_coverage_width(seeds, 0.10) == pytest.approx(2.0)
    # NaN rows are dropped; a single row counts only on an exact hit
    rows_nan = rows.copy()
    rows_nan.loc[2, "mean_log_width"] = np.nan
    assert M.matched_coverage_width(rows_nan, 0.09) == pytest.approx(2.5) and np.isnan(M.matched_coverage_width(rows_nan, 0.11))
    assert M.matched_coverage_width(rows.iloc[[1]], 0.10) == pytest.approx(2.0)
    assert np.isnan(M.matched_coverage_width(rows.iloc[[1]], 0.11))
    assert np.isnan(M.matched_coverage_width(rows.iloc[:0], 0.10))
    with pytest.raises(KeyError):
        M.matched_coverage_width(rows.drop(columns=["eta"]), 0.10)
    with pytest.raises(ValueError):
        M.matched_coverage_width(rows, 0.10, multi="first")


def test_matched_coverage_width_non_monotone_sweep_and_details():
    # exceedance goes 0.08 -> 0.12 -> 0.09: alpha = 0.10 is crossed twice
    # segment 1: t = 0.5 -> 3 + 0.5 (1 - 3) = 2.0; segment 2: t = 2/3 -> 1 + (2/3)(2 - 1) = 5/3
    rows = pd.DataFrame({"eta": [0.01, 0.02, 0.05], "exceedance": [0.08, 0.12, 0.09],
                         "mean_log_width": [3.0, 1.0, 2.0]})
    d = M.matched_coverage_width(rows, 0.10, details=True)
    assert d["n_crossings"] == 2 and d["n_eta"] == 3
    assert d["exc_min"] == pytest.approx(0.08) and d["exc_max"] == pytest.approx(0.12)
    assert d["width"] == pytest.approx((2.0 + 5.0 / 3.0) / 2)
    assert d["segments"] == [(0.01, 0.02), (0.02, 0.05)]
    assert M.matched_coverage_width(rows, 0.10, multi="min") == pytest.approx(5.0 / 3.0)
    d_out = M.matched_coverage_width(rows, 0.2, details=True)
    assert np.isnan(d_out["width"]) and d_out["n_crossings"] == 0 and d_out["segments"] == []
    # matched-coverage comparison with the delayed/none reference: same alpha, two arms
    ref = pd.DataFrame({"eta": [0.01, 0.02, 0.05], "exceedance": [0.07, 0.10, 0.13], "mean_log_width": [3.5, 2.5, 1.5]})
    assert M.matched_coverage_width(rows, 0.10, multi="min") - M.matched_coverage_width(ref, 0.10) == pytest.approx(5.0 / 3.0 - 2.5)


# ------------------------------------------------------------------------------ quantile score
def test_pinball_known_values_log_and_raw():
    s = M.pinball([2.0, 1.0], [1.0, 2.0], 0.9, "log")
    assert s[0] == pytest.approx(0.1 * math.log(2))      # y <= u: (1 - 0.9)(log 2 - 0)
    assert s[1] == pytest.approx(0.9 * math.log(2))      # y > u:  (0 - 0.9)(0 - log 2)
    r = M.pinball([2.0, 1.0], [1.0, 2.0], 0.9, "raw")
    assert r[0] == pytest.approx(0.1) and r[1] == pytest.approx(0.9)
    assert np.isnan(M.pinball([1.0], [np.nan], 0.9)[0])


def test_quantile_score_table_and_scale():
    fc = toy_fc([0, 1], log_upper=[math.log(2.0), 0.0], y=[1.0, 2.0])
    assert M.quantile_score(fc, 0.9, "log") == pytest.approx(0.5 * (0.1 + 0.9) * math.log(2))
    assert M.quantile_score(fc, 0.9, "raw") == pytest.approx(0.5 * (0.1 + 0.9))
    with pytest.warns(UserWarning):
        M.quantile_score(fc, 0.1)       # alpha passed where level expected
    with pytest.raises(ValueError):
        M.quantile_score(fc, 0.9, "sqrt")


def test_pinball_is_minimised_at_the_quantile():
    rng = np.random.default_rng(0)
    y = np.exp(rng.normal(size=20_000))
    grid = np.exp(np.linspace(-1, 3, 401))
    scores = [M.pinball(np.full_like(y, u), y, 0.9, "log").mean() for u in grid]
    assert math.log(grid[int(np.argmin(scores))]) == pytest.approx(stats.norm.ppf(0.9), abs=0.05)


def test_loss_differential_aligns_on_origins():
    a = toy_fc([0, 1, 0], log_upper=[math.log(2), 0.0, math.log(2)], y=[1.0, 2.0, 1.0])
    b = a.copy()
    b["log_upper"] = b["log_upper"] + 0.5
    b["err"] = (b["y"] > np.exp(b["log_upper"])).astype(float)
    d = M.loss_differential(a, b.iloc[::-1], 0.9)
    assert d.shape == (3,) and np.all(np.isfinite(d))
    with pytest.raises(ValueError):
        M.loss_differential(a, b.iloc[:2], 0.9)


# -------------------------------------------------------------------------------- shift events
def test_shift_events_up_bar_is_exact():
    bpd = 24
    x = np.ones(60 * bpd)
    b = 45 * bpd
    x[b:] = 10.0
    ev = M.shift_events(x, bpd, k_mult=2.0, median_days=30)
    # rv[k] = 24 + 9 (k - b + 1) > 48  <=>  k - b + 1 >= 3  <=>  k = b + 2
    assert list(ev["kind"]) == ["up"] and int(ev.loc[0, "bar"]) == b + 2
    assert ev.loc[0, "ref"] == pytest.approx(24.0)


def test_shift_events_down_after_long_plateau_and_not_after_short_burst():
    bpd = 24
    x = np.ones(140 * bpd)
    x[40 * bpd: 100 * bpd] = 10.0            # 60-day plateau: the median adapts, the step down is a 'down'
    ev = M.shift_events(x, bpd, k_mult=2.0, median_days=30)
    down = ev[ev["kind"] == "down"]
    b = 100 * bpd
    # rv[k] = 240 - 9 (k - b + 1) < 120  <=>  k - b + 1 >= 14  <=>  k = b + 13
    assert len(down) == 1 and int(down["bar"].iloc[0]) == b + 13
    x2 = np.ones(80 * bpd)
    x2[45 * bpd: 48 * bpd] = 10.0            # 3-day burst: its end is not a downward shift
    ev2 = M.shift_events(x2, bpd, k_mult=2.0, median_days=30)
    assert list(ev2["kind"]) == ["up"]


def test_shift_events_min_separation():
    bpd = 24
    x = np.ones(80 * bpd)
    x[45 * bpd: 45 * bpd + 6] = 10.0
    x[47 * bpd: 47 * bpd + 6] = 10.0         # second spike two days later
    assert len(M.shift_events(x, bpd, 2.0, median_days=30, min_separation=bpd)) == 2
    assert len(M.shift_events(x, bpd, 2.0, median_days=30, min_separation=5 * bpd)) == 1


def test_shift_events_handles_missing_bars_and_empty():
    bpd = 24
    x = np.ones(60 * bpd)
    x[50 * bpd] = np.nan
    ev = M.shift_events(x, bpd, 2.0, median_days=30)
    assert len(ev) == 0 and list(ev.columns) == ["bar", "kind", "ratio", "rv", "ref"]


# -------------------------------------------------------------------------- recovery metrics
def test_excess_misses_after_known_counts():
    err = np.zeros(100)
    err[10:16] = 1                           # 6 misses right after the event at origin 10
    err[40] = 1
    fc = toy_fc(err)
    ev = events_at((fc.loc[10, "issue_bar"], "up"), (fc.loc[95, "issue_bar"], "up"))
    t = M.excess_misses_after(fc, ev, L=20, alpha=0.1)
    assert len(t) == 1 and t.loc[0, "j0"] == 10 and t.loc[0, "misses"] == 6
    assert t.loc[0, "excess"] == pytest.approx(6 - 0.1 * 20)
    t2 = M.excess_misses_after(fc, ev, L=20, alpha=0.1, require_full=False)
    assert len(t2) == 2 and t2.loc[1, "n_origins"] == 5 and not t2.loc[1, "complete"]


def test_excess_misses_event_between_origins_and_voids():
    err = np.zeros(50)
    err[[20, 21]] = 1
    void = np.zeros(50, dtype=bool)
    void[22] = True
    fc = toy_fc(err, void=void)
    ev = events_at((fc.loc[20, "issue_bar"] - 1, "up"))   # bar just before origin 20 -> j0 = 20
    t = M.excess_misses_after(fc, ev, L=10, alpha=0.1)
    assert t.loc[0, "j0"] == 20 and t.loc[0, "n_valid"] == 9 and t.loc[0, "misses"] == 2
    assert t.loc[0, "excess"] == pytest.approx(2 - 0.9)


def test_excess_misses_after_overlap_raises_or_drops():
    err = np.zeros(100)
    err[10:13] = 1                           # 3 misses in the first window
    err[30] = 1                              # 1 miss in the second (overlapping) window
    fc = toy_fc(err)
    b = fc["issue_bar"]
    L = 25
    # up events at origins 10 and 30: 20 < L apart -> overlapping windows
    ev = events_at((b[10], "up"), (b[30], "up"))
    with pytest.raises(ValueError, match="closer than L=25"):
        M.excess_misses_after(fc, ev, L, 0.1)
    with pytest.raises(ValueError):
        M.excess_misses_after(fc, ev, L, 0.1, on_overlap="ignore")
    with pytest.warns(UserWarning, match="dropping 1 event"):
        t = M.excess_misses_after(fc, ev, L, 0.1, on_overlap="drop")
    assert len(t) == 1 and t.loc[0, "j0"] == 10 and t.loc[0, "misses"] == 4     # origin 30 lies in window 10
    # a 'down' event in between is a different kind: no overlap
    ev_mixed = events_at((b[10], "up"), (b[20], "down"), (b[60], "up"))
    t2 = M.excess_misses_after(fc, ev_mixed, L, 0.1)
    assert list(t2["kind"]) == ["up", "down", "up"] and list(t2["j0"]) == [10, 20, 60]
    # exactly L origins apart is NOT an overlap; an event past the last origin never participates
    ev_ok = events_at((b[10], "up"), (b[35], "up"), (b[99] + 5, "up"))
    t3 = M.excess_misses_after(fc, ev_ok, L, 0.1)
    assert list(t3["j0"]) == [10, 35]
    # drop is greedy: with three events 20 apart the middle one goes, the third (40 from the first) stays
    ev3 = events_at((b[10], "up"), (b[30], "up"), (b[50], "up"))
    with pytest.warns(UserWarning):
        t4 = M.excess_misses_after(fc, ev3, L, 0.1, on_overlap="drop")
    assert list(t4["j0"]) == [10, 50]
    # the mask-style call used by sim_study (alpha = 0) sees the same check
    with pytest.raises(ValueError):
        M.excess_misses_after(fc, ev, L, 0.0, require_full=True)


def test_time_to_recover_worked_example():
    err = np.zeros(200)
    err[10:20] = 1                           # 10 consecutive misses from the event origin
    fc = toy_fc(err)
    ev = events_at((fc.loc[10, "issue_bar"], "up"))
    # window ending at j0 + t holds 29 - t misses (t >= 19); first m/20 - 0.1 <= 0.05 at t = 26 -> 27
    t = M.time_to_recover(fc, ev, alpha=0.1, tol=0.05, window=20)                 # default: one-sided
    assert t.loc[0, "origins_to_recover"] == 27
    assert t.loc[0, "exceedance_at_recovery"] == pytest.approx(0.15)
    two = M.time_to_recover(fc, ev, alpha=0.1, tol=0.05, window=20, two_sided=True)
    assert two.loc[0, "origins_to_recover"] == 27                                 # same here: the rate crosses from above
    one = M.time_to_recover(fc, ev, alpha=0.1, tol=0.05, window=20, two_sided=False)
    assert one.loc[0, "origins_to_recover"] == 27
    # never recovers within 25 origins in either direction (rate still 0.25 at t = 24)
    assert np.isnan(M.time_to_recover(fc, ev, 0.1, 0.05, 20, max_origins=25).loc[0, "origins_to_recover"])
    assert np.isnan(M.time_to_recover(fc, ev, 0.1, 0.05, 20, two_sided=True, max_origins=25).loc[0, "origins_to_recover"])


def test_time_to_recover_direction_default_is_one_sided():
    # zero misses after the event: recovered at the first full window one-sided (default), never two-sided
    fc2 = toy_fc(np.zeros(60))
    ev2 = events_at((fc2.loc[5, "issue_bar"], "up"))
    assert M.time_to_recover(fc2, ev2, 0.1, 0.05, 20).loc[0, "origins_to_recover"] == 20
    assert M.time_to_recover(fc2, ev2, 0.1, 0.05, 20, two_sided=False).loc[0, "origins_to_recover"] == 20
    assert np.isnan(M.time_to_recover(fc2, ev2, 0.1, 0.05, 20, two_sided=True).loc[0, "origins_to_recover"])
    # the protocol setting (window 24, tol 0.02, alpha 0.10): two-sided accepts exactly 2 misses in 24 only
    err = np.zeros(120)
    err[10:14] = 1                           # 4 misses then nothing: over-coverage afterwards
    fc = toy_fc(err)
    ev = events_at((fc.loc[10, "issue_bar"], "up"))
    one = M.time_to_recover(fc, ev, 0.1, 0.02, 24)
    two = M.time_to_recover(fc, ev, 0.1, 0.02, 24, two_sided=True)
    # misses at origins 10..13; the window ending at j0 + t covers origins t - 13 .. t + 10 (t >= 23):
    # t = 23 -> 4 misses (0.167, dev 0.067 > 0.02); t = 24 -> 3 (0.125, dev 0.025 > 0.02);
    # t = 25 -> 2 (0.083, dev -0.017 <= 0.02) -> origins_to_recover = 26 in both directions
    assert one.loc[0, "origins_to_recover"] == 26 and one.loc[0, "exceedance_at_recovery"] == pytest.approx(2 / 24)
    assert two.loc[0, "origins_to_recover"] == 26
    # with a single lone miss the two-sided variant never recovers (1/24 is outside [0.08, 0.12]) but the
    # one-sided one does at the first full window
    err1 = np.zeros(120)
    err1[10] = 1
    fc1 = toy_fc(err1)
    assert M.time_to_recover(fc1, ev, 0.1, 0.02, 24).loc[0, "origins_to_recover"] == 24
    assert np.isnan(M.time_to_recover(fc1, ev, 0.1, 0.02, 24, two_sided=True).loc[0, "origins_to_recover"])


def test_lead_times():
    err = np.array([1, 1, 0, 1])
    detect = np.array([STRIDE + 10, 2 * STRIDE + H, np.nan, 4 * STRIDE + 70])
    lt = M.lead_times(toy_fc(err, detect=detect))
    assert sorted(lt.tolist()) == [2, H - 10]
    assert sorted(M.lead_times(toy_fc(err, detect=detect), early_only=False).tolist()) == [0, 2, H - 10]


def test_post_event_mask_and_origin_index():
    fc = toy_fc(np.zeros(10))
    ev = events_at((fc.loc[3, "issue_bar"] + 1, "up"), (fc.loc[8, "issue_bar"], "down"))
    assert M.event_origin_index(fc, ev).tolist() == [4, 8]
    m = M.post_event_mask(fc, ev, L=3, kind="up")
    assert m.tolist() == [False] * 4 + [True] * 3 + [False] * 3
    assert M.post_event_mask(fc, ev, L=5).sum() == 6      # rows 4..8 and 8..9 overlap at row 8


# ---------------------------------------------------------------------------------- diagnostics
def test_d1_c_profile_toy():
    c = [0.5, 0.0, -0.1, 0.2, 0.0]
    t = M.d1_c_profile(toy_fc(np.zeros(5), c=c), cmax=0.5)
    row = t.loc["all"]
    assert row["p_pos"] == pytest.approx(0.4) and row["p_neg"] == pytest.approx(0.2)
    assert row["p_zero"] == pytest.approx(0.4) and row["p_cap"] == pytest.approx(0.2)
    assert row["mean_c"] == pytest.approx(0.12) and row["n"] == 5
    assert "calm" in t.index


def test_d2_feasibility_matches_review_numbers():
    d = M.d2_feasibility(72, 0.1, 0.0, horizon=72, stride=12)
    base = window_feasibility(72, 0.1, 0.0, 72, 12)
    assert all(d[k] == base[k] for k in base)
    assert d["K"] == 5 and d["R_calm"] == 67 and d["tighten_feasible"]
    # gated tightens iff rm <= 2 of the 67 resolved: ~3% i.i.d. (phase0_review M1)
    assert d["p_tighten_null"] == pytest.approx(stats.binom.cdf(2, 67, 0.1))
    assert 0.02 < d["p_tighten_null"] < 0.04
    # gated_resolved tightens iff rm/67 < 0.1, i.e. rm <= 6
    assert d["p_tighten_v2_null"] == pytest.approx(stats.binom.cdf(6, 67, 0.1))
    assert d["p_tighten_overcov"] > d["p_tighten_null"]
    d24 = M.d2_feasibility(24, 0.1, 0.0, 72, 12)
    assert not d24["tighten_feasible"] and d24["p_tighten_null"] == 0.0 and d24["p_tighten_v2_null"] > 0
    d95 = M.d2_feasibility(72, 0.05, 0.0, 72, 12)
    assert not d95["tighten_feasible"] and d95["p_tighten_null"] == 0.0


def test_d3_theta_by_regime_with_reference():
    fc = toy_fc(np.zeros(4), theta=[1.0, 3.0, 5.0, 7.0], regime=["a", "a", "b", "b"])
    ref = toy_fc(np.zeros(4), theta=[0.0, 0.0, 1.0, 1.0], regime=["a", "a", "b", "b"])
    t = M.d3_theta_by_regime(fc, ref)
    assert t.loc["a", "theta_mean"] == pytest.approx(2.0) and t.loc["b", "theta_diff"] == pytest.approx(5.0)
    assert t.loc["all", "theta_mean"] == pytest.approx(4.0) and t.loc["all", "theta_diff"] == pytest.approx(3.5)


def test_d4_conditional_post_windows_and_reference():
    err = np.zeros(40)
    err[10:14] = 1                           # 4 misses in the 8 origins after the up event
    lu = np.zeros(40)
    lu[10:18] = 0.5
    reg = np.array(["calm"] * 40, dtype=object)
    reg[30:] = "down"
    fc = toy_fc(err, log_upper=lu, regime=reg)
    ref = toy_fc(np.zeros(40), regime=reg)
    ev = events_at((fc.loc[10, "issue_bar"], "up"), (fc.loc[30, "issue_bar"], "down"))
    t = M.d4_conditional(fc, L=8, events=ev, reference_fc=ref)
    assert t.loc["post_up", "n"] == 8 and t.loc["post_up", "exceedance"] == pytest.approx(0.5)
    assert t.loc["post_up", "mean_log_width"] == pytest.approx(0.5)
    assert t.loc["post_up", "width_excess"] == pytest.approx(0.5)
    assert t.loc["post_down", "n"] == 8 and t.loc["post_down", "exceedance"] == 0.0
    assert t.loc["down", "n"] == 10 and t.loc["calm", "exceedance"] == pytest.approx(4 / 30)
    assert t.loc["all", "exceedance_ref"] == 0.0


def test_d5_null_is_zero_on_independent_misses():
    rng = np.random.default_rng(7)
    n, L = 4000, 24
    err = (rng.random(n) < 0.1).astype(float)
    c = np.where(rng.random(n) < 0.4, 0.3, 0.0)      # c independent of the outcomes
    fc = toy_fc(err, c=c)
    r = M.d5_paired_conditional_miss(fc, L, rng=np.random.default_rng(1), n_boot=300, block=48)
    assert r["n_eligible"] == n - L and r["n_pos"] + r["n_zero"] == r["n_eligible"]
    assert abs(r["diff"]) < 0.03 and r["diff_lo"] < 0.0 < r["diff_hi"]
    assert abs(r["cf_diff"]) < 0.03 and r["cf_diff_lo"] < 0.0 < r["cf_diff_hi"]
    assert r["idx"].shape == (300, n - L)


def test_d5_detects_dependence_and_counterfactual_separates_circularity():
    rng = np.random.default_rng(11)
    n, L = 3000, 20
    err = (rng.random(n) < 0.1).astype(float)
    c = np.zeros(n)
    for j in range(100, n - L, 100):
        c[j] = 0.4
        err[j + 1: j + 1 + L] = (rng.random(L) < 0.6)   # misses cluster after c > 0
    fc = toy_fc(err, c=c)
    r = M.d5_paired_conditional_miss(fc, L, rng=np.random.default_rng(2), n_boot=300, block=50)
    assert r["diff"] > 0.3 and r["diff_lo"] > 0.0
    # counterfactual: theta-only bound exp(0) = 1 while the issued bound has c = 0.4 at the c > 0 origins;
    # toy y = 0.5 u on a cover, so the theta-only bound still covers -> cf contrast equals the realized one
    assert r["cf_diff"] == pytest.approx(r["diff"])
    # now make covers *only* due to c: y = 1.2 for covered rows in the windows after c > 0
    fc2 = fc.copy()
    fc2["log_upper"] = 0.4
    fc2["err"] = (fc2["y"] > np.exp(0.4)).astype(float)
    win = M.post_event_mask(fc2, [{"bar": b, "kind": "up"} for b in fc2.loc[c > 0, "issue_bar"] + 1], L)
    fc2.loc[win & (fc2["err"] == 0), "y"] = 1.2
    r2 = M.d5_paired_conditional_miss(fc2, L, rng=np.random.default_rng(3), n_boot=50, block=50)
    assert r2["cf_miss_given_pos"] == pytest.approx(1.0)


def test_d5_shared_idx_and_certain_miss_rule():
    err = np.zeros(60)
    err[[5, 30]] = 1
    fc = toy_fc(err, c=np.where(np.arange(60) % 2 == 0, 0.1, 0.0))
    fc.loc[30, "y"] = np.nan
    fc.loc[30, "y_known"] = False              # certain miss with unknown Y, c >= 0 -> theta-only miss too
    idx = M.stationary_block_bootstrap_indices(50, 5, 20, np.random.default_rng(0))
    r = M.d5_paired_conditional_miss(fc, 10, idx=idx)
    assert r["n_eligible"] == 50 and r["cf_miss_given_pos"] >= 0.0 and r["idx"] is idx
    with pytest.raises(ValueError):
        M.d5_paired_conditional_miss(fc, 10, idx=idx[:, :10])


def test_d6_oracle_gap():
    fc = toy_fc([0, 0, 0, 0], log_upper=[1.0, 2.0, 3.0, 4.0], oracle=[0.5, 1.0, 1.0, 1.0],
                regime=["a", "a", "b", "b"], y=[1.0, 1.0, 1.0, 4.0])
    t = M.d6_oracle_gap(fc)
    assert t.loc["a", "mean_gap"] == pytest.approx(0.75) and t.loc["b", "mean_gap"] == pytest.approx(2.5)
    assert t.loc["all", "mean_gap"] == pytest.approx(1.625)
    assert t.loc["all", "oracle_exceedance"] == pytest.approx(0.25)     # only y = 4 > e^1
    with pytest.raises(KeyError):
        M.d6_oracle_gap(toy_fc([0, 0]))


def test_d8_excess_width_hours():
    n, W = 40, 10
    ref_err = np.zeros(n)
    ref_err[[12, 15]] = 1                      # reference misses twice inside the window
    ref = toy_fc(ref_err, log_upper=np.zeros(n))
    ref.loc[[12, 15], "y"] = 1.05              # 1 < y < e^0.1: the reference misses, a 0.1-wider bound covers
    ours = ref.copy()
    ours["log_upper"] = 0.1                    # 0.1 wider everywhere
    ours["err"] = (ours["y"] > np.exp(ours["log_upper"])).astype(float)
    ev = events_at((ref.loc[10, "issue_bar"], "up"))
    t = M.d8_excess_width_hours(ours, ref, ev, W)
    assert t.loc[0, "n"] == W and t.loc[0, "excess_total"] == pytest.approx(1.0)
    assert t.loc[0, "excess_prevented"] == pytest.approx(0.2) and t.loc[0, "excess_other"] == pytest.approx(0.8)
    assert t.loc[0, "n_prevented"] == 2 and t.loc[0, "n_caused"] == 0 and t.loc[0, "complete"]


def test_d9_null_stats_against_reference_and_theta_only():
    n = 50
    c = np.where(np.arange(n) % 5 == 0, 0.25, 0.0)
    fc = toy_fc(np.zeros(n), c=c, theta=np.full(n, 0.3))
    ref = toy_fc(np.zeros(n), theta=np.full(n, 0.3))
    r = M.d9_null_stats(fc, ref)
    assert r["mean_c"] == pytest.approx(0.05) and r["p_cpos"] == pytest.approx(0.2) and r["p_cneg"] == 0.0
    assert r["width_diff"] == pytest.approx(0.05) and r["reference"] == "reference_fc"
    r2 = M.d9_null_stats(fc)
    assert r2["reference"] == "theta_only" and r2["width_diff"] == pytest.approx(0.05)
    assert r2["mean_log_width_ref"] == pytest.approx(0.3)


# ------------------------------------------------------------------------- bootstrap and tests
def test_bootstrap_indices_shape_range_and_block_structure():
    n, B, blk = 500, 400, 20
    idx = M.stationary_block_bootstrap_indices(n, blk, B, np.random.default_rng(0))
    assert idx.shape == (B, n) and idx.dtype.kind == "i"
    assert idx.min() >= 0 and idx.max() < n
    breaks = idx[:, 1:] != (idx[:, :-1] + 1) % n
    assert abs(breaks.mean() - 1.0 / blk) < 0.01          # new block with prob 1/expected_block
    assert np.all(idx == M.stationary_block_bootstrap_indices(n, blk, B, np.random.default_rng(0)))
    assert not np.all(idx == M.stationary_block_bootstrap_indices(n, blk, B, np.random.default_rng(1)))
    one = M.stationary_block_bootstrap_indices(n, n * 50, 3, np.random.default_rng(2))
    assert np.all(one[:, 1:] == (one[:, :-1] + 1) % n)  # one block each (very long expected length)
    iid = M.stationary_block_bootstrap_indices(1000, 1, 5, np.random.default_rng(3))
    assert iid.shape == (5, 1000)


def test_paired_bootstrap_ci_constant_shift_and_shared_blocks():
    rng = np.random.default_rng(0)
    b = rng.normal(size=300)
    a = b + 0.7
    idx = M.stationary_block_bootstrap_indices(300, 30, 200, rng)
    r = M.paired_bootstrap_ci(np.mean, a, b, idx)
    assert r["estimate"] == pytest.approx(0.7) and r["lo"] == pytest.approx(0.7) and r["hi"] == pytest.approx(0.7)
    assert r["boot"].shape == (200,)
    r2 = M.paired_bootstrap_ci(np.nanmean, np.where(np.arange(300) % 7 == 0, np.nan, a), b, idx)
    assert r2["lo"] < r2["estimate"] < r2["hi"]


def test_event_bootstrap_indices_shape_range_and_determinism():
    idx = M.event_bootstrap_indices(7, 300, np.random.default_rng(0))
    assert idx.shape == (300, 7) and idx.dtype.kind == "i"
    assert idx.min() >= 0 and idx.max() < 7
    assert np.array_equal(idx, M.event_bootstrap_indices(7, 300, np.random.default_rng(0)))
    assert np.array_equal(idx, M.event_bootstrap_indices(7, 300, 0))               # int seed accepted
    assert not np.array_equal(idx, M.event_bootstrap_indices(7, 300, np.random.default_rng(1)))
    # i.i.d. draws: every event index appears with frequency ~ 1/7
    freq = np.bincount(idx.ravel(), minlength=7) / idx.size
    assert np.all(np.abs(freq - 1 / 7) < 0.03)
    with pytest.raises(ValueError):
        M.event_bootstrap_indices(0, 10, 0)
    with pytest.raises(ValueError):
        M.event_bootstrap_indices(5, 0, 0)


def test_event_bootstrap_ci_constant_small_n_and_shared_index():
    idx = M.event_bootstrap_indices(6, 500, np.random.default_rng(0))
    m, lo, hi = M.event_bootstrap_ci(np.full(6, 1.5), idx)
    assert m == pytest.approx(1.5) and lo == pytest.approx(1.5) and hi == pytest.approx(1.5)
    # fewer than 5 events: the mean is reported, the CI suppressed (unless min_events is lowered)
    idx4 = M.event_bootstrap_indices(4, 200, 0)
    m4, lo4, hi4 = M.event_bootstrap_ci([1.0, 2.0, 3.0, 4.0], idx4)
    assert m4 == pytest.approx(2.5) and np.isnan(lo4) and np.isnan(hi4)
    m4b, lo4b, hi4b = M.event_bootstrap_ci([1.0, 2.0, 3.0, 4.0], idx4, min_events=1)
    assert m4b == pytest.approx(2.5) and 1.0 <= lo4b < 2.5 < hi4b <= 4.0
    # paired use: the SAME idx on two arms' per-event excess gives a CI for the mean difference
    rng = np.random.default_rng(3)
    ours = rng.normal(0.0, 1.0, 6)
    ref = ours + 2.0
    m_d, lo_d, hi_d = M.event_bootstrap_ci(ours - ref, idx)
    assert m_d == pytest.approx(-2.0) and lo_d == pytest.approx(-2.0) and hi_d == pytest.approx(-2.0)
    # NaN events are skipped; wrong index shape or out-of-range entries are rejected; empty input -> NaNs
    m_n, lo_n, hi_n = M.event_bootstrap_ci([1.0, np.nan, 3.0, 5.0, 7.0, 9.0], idx)
    assert m_n == pytest.approx(5.0) and lo_n <= m_n <= hi_n
    with pytest.raises(ValueError):
        M.event_bootstrap_ci(np.ones(6), idx[:, :5])
    with pytest.raises(ValueError):
        M.event_bootstrap_ci(np.ones(6), idx + 1)
    assert all(np.isnan(v) for v in M.event_bootstrap_ci([], np.zeros((10, 0), dtype=int)))


def test_event_bootstrap_ci_matches_normal_theory_at_large_n():
    rng = np.random.default_rng(11)
    n = 400
    d = rng.normal(0.5, 1.0, n)
    idx = M.event_bootstrap_indices(n, 4000, rng)
    m, lo, hi = M.event_bootstrap_ci(d, idx, level=0.95)
    assert m == pytest.approx(d.mean())
    half = 1.96 * d.std(ddof=1) / math.sqrt(n)
    assert lo == pytest.approx(m - half, abs=0.25 * half) and hi == pytest.approx(m + half, abs=0.25 * half)
    m90, lo90, hi90 = M.event_bootstrap_ci(d, idx, level=0.90)
    assert lo < lo90 < m90 < hi90 < hi


def test_hac_lag_is_pending_count_times_mult():
    from evf.calibration import pending_count
    assert M.hac_lag(72, 12) == pending_count(72, 12) == 5
    assert M.hac_lag(288, 12) == 23 and M.hac_lag(12, 12) == 0 and M.hac_lag(72, 12, mult=2) == 10
    assert M.hac_lag(70, 12) == 5                                   # ceil(70/12) - 1
    assert isinstance(M.hac_lag(72, 12), int)
    with pytest.raises(ValueError):
        M.hac_lag(72, 12, mult=0)
    rng = np.random.default_rng(2)
    r = M.diebold_mariano_hac(rng.normal(size=300), lag=M.hac_lag(72, 12))
    assert r["lag"] == 5


def test_diebold_mariano_iid_matches_t_test():
    rng = np.random.default_rng(5)
    d = rng.normal(0.1, 1.0, 400)
    r = M.diebold_mariano_hac(d, lag=0)
    tt = stats.ttest_1samp(d, 0.0)
    assert r["t"] == pytest.approx(tt.statistic * math.sqrt(400 / 399))     # 1/n vs 1/(n-1) variance
    assert r["t_hln"] == pytest.approx(tt.statistic) and r["p_hln"] == pytest.approx(tt.pvalue)
    assert r["p_value"] == pytest.approx(2 * stats.norm.sf(abs(r["t"])))
    r5 = M.diebold_mariano_hac(d, lag=5)
    assert abs(r5["t"] - r["t"]) < 0.3 * abs(r["t"]) and r5["n"] == 400 and r5["lag"] == 5
    big = M.diebold_mariano_hac(rng.normal(1.0, 0.1, 200), lag=3)
    assert big["p_value"] < 1e-10
    assert M.diebold_mariano_hac(np.concatenate([d, [np.nan]]), 0)["n"] == 400
    with pytest.raises(ValueError):
        M.diebold_mariano_hac(d, lag=400)


def test_diebold_mariano_hac_accounts_for_autocorrelation():
    rng = np.random.default_rng(9)
    z = rng.normal(size=5000)
    ma = z[5:] + z[4:-1] + z[3:-2] + z[2:-3] + z[1:-4] + z[:-5]      # MA(5): 6 x variance of the mean
    r0, r5 = M.diebold_mariano_hac(ma, 0), M.diebold_mariano_hac(ma, 5)
    assert r5["se"] > 1.8 * r0["se"]


def test_holm_toy_vector():
    adj = M.holm([0.01, 0.04, 0.03, 0.2])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert M.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert M.holm([0.001]) == pytest.approx([0.001])
    with pytest.raises(ValueError):
        M.holm([0.1, np.nan])


# ------------------------------------------------------------- integration with the calibrator
def test_forecast_table_consistent_with_calibrator():
    rng = np.random.default_rng(1)
    x = 1e-6 * rng.standard_t(5, 20_000) ** 2
    x[9_000:] *= 4
    x[15_000] = np.nan                                  # one missing bar -> voids and/or certain misses
    o = np.arange(STRIDE, len(x) - 80, STRIDE)
    base = np.full(len(o), math.log(H * 1e-6 * 1.5))
    cal = run_series(x, o, base, alpha=0.1, horizon=H, eta=0.05, integrator="when_known",
                     correction="gated", window=24, kappa=2.0, cmax=0.5)
    fc = M.forecast_table(cal, x, regime=np.where(o < 9_000, "calm", "post"))
    assert len(fc) == len(o) and list(fc["issue_bar"]) == list(o)
    known = fc["y_known"] & ~fc["void"]
    assert np.array_equal(fc.loc[known, "err"].to_numpy(), (fc.loc[known, "y"] > np.exp(fc.loc[known, "log_upper"])).to_numpy())
    assert fc["void"].sum() > 0 and fc.loc[fc["void"], "err"].isna().all() and fc.loc[fc["void"], "y"].isna().all()
    assert np.allclose(fc["log_upper"], fc["base_log_upper"] + fc["theta"] + fc["correction"])
    assert M.exceedance(fc) == pytest.approx(np.mean([f.err for f in cal.forecasts if not f.void]))
    lt = M.lead_times(fc)
    assert lt.size > 0 and lt.min() >= 1 and lt.max() <= H - 1
    h = M.headline(fc, 0.1, cmax=0.5)
    assert h["n_void"] == fc["void"].sum() and h["n_early"] == lt.size and 0 <= h["p_cap"] <= 1
    with pytest.raises(ValueError):
        M.forecast_table(cal, x, regime=["a"])


def test_multi_run_table_is_rejected():
    fc = toy_fc(np.zeros(5))
    with pytest.raises(ValueError):
        M.excess_misses_after(pd.concat([fc, fc]), events_at((12, "up")), 2, 0.1)
    with pytest.raises(KeyError):
        M.exceedance(fc.drop(columns=["void"]))
