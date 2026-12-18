import math

import numpy as np
import pytest

from evf.calibration import EarlyFeedbackCalibrator, run_series, window_feasibility, pending_count

STRIDE = 12


def _sim(n_bars, seed=0, shift_at=None, shift=4.0):
    rng = np.random.default_rng(seed)
    sig2 = np.full(n_bars, 1e-6)
    if shift_at is not None:
        sig2[shift_at:] *= shift
    return sig2 * rng.standard_t(5, n_bars) ** 2


def _origins(n_bars):
    return np.arange(STRIDE, n_bars, STRIDE)


def _base(n_origins, horizon, value=None):
    # deliberately misspecified constant base bound
    return np.full(n_origins, math.log(horizon * 1e-6 * (value or 1.5)))


def test_telescoping_invariant_both_integrators():
    x = _sim(20_000, seed=1, shift_at=10_000)
    o = _origins(len(x) - 80)
    for integ in ("delayed", "when_known"):
        cal = run_series(x, o, _base(len(o), 72), alpha=0.1, horizon=72, eta=0.05,
                         integrator=integ)
        assert cal.n_pending == 0
        tot = sum(f.credited for f in cal.forecasts)
        expect = 0.05 * sum(f.err - 0.1 for f in cal.forecasts if not f.void)
        assert math.isclose(cal.theta - cal.theta0, tot, abs_tol=1e-9)
        assert math.isclose(tot, expect, abs_tol=1e-9)


def test_early_miss_is_exact_and_resolves_once():
    x = _sim(20_000, seed=2, shift_at=8_000)
    o = _origins(len(x) - 80)
    cal = run_series(x, o, _base(len(o), 72), alpha=0.1, horizon=72, eta=0.05,
                     integrator="when_known", correction="gated", window=24)
    early = 0
    for f in cal.forecasts:
        assert f.resolved and f.err in (0, 1)
        y = x[f.issue_bar + 1: f.end_bar + 1].sum()
        assert f.err == int(y > f.upper)
        if f.miss_known:
            assert f.err == 1 and f.issue_bar < f.detect_bar <= f.end_bar
            early += f.detect_bar < f.end_bar
    assert early > 0  # early detections actually occur at H=6h


def test_negative_control_no_pending_when_horizon_equals_stride():
    x = _sim(30_000, seed=3, shift_at=15_000)
    o = _origins(len(x) - 20)
    b = _base(len(o), STRIDE)
    runs = {}
    for integ, corr in [("delayed", "none"), ("when_known", "none"),
                        ("delayed", "resolved"), ("delayed", "naive"), ("delayed", "gated")]:
        cal = run_series(x, o, b, alpha=0.1, horizon=STRIDE, eta=0.05, integrator=integ,
                         correction=corr, window=24, tau=0.0)
        runs[(integ, corr)] = np.array([f.upper for f in cal.forecasts])
    # Exact equality (not allclose): at K = 0 the code paths must coincide bit-for-bit (Corollary 3).
    assert np.array_equal(runs[("delayed", "none")], runs[("when_known", "none")])
    assert np.array_equal(runs[("delayed", "resolved")], runs[("delayed", "naive")])
    assert np.array_equal(runs[("delayed", "resolved")], runs[("delayed", "gated")])


def test_early_feedback_matters_when_pending():
    x = _sim(30_000, seed=4, shift_at=15_000)
    o = _origins(len(x) - 80)
    b = _base(len(o), 72)
    u = [np.array([f.upper for f in run_series(x, o, b, alpha=0.1, horizon=72, eta=0.05,
                                                integrator=i).forecasts])
         for i in ("delayed", "when_known")]
    assert not np.allclose(u[0], u[1])


def test_long_run_coverage_within_lemma_scale():
    x = _sim(400_000, seed=5, shift_at=200_000, shift=3.0)
    o = _origins(len(x) - 80)
    for integ, corr in [("delayed", "none"), ("when_known", "none"), ("delayed", "gated")]:
        cal = run_series(x, o, _base(len(o), 72, 0.5), alpha=0.1, horizon=72, eta=0.05,
                         integrator=integ, correction=corr, window=24, kappa=2.0, cmax=0.5)
        errs = np.array([f.err for f in cal.forecasts if not f.void])
        assert abs(errs.mean() - 0.1) < 0.01, (integ, corr, errs.mean())


def test_gated_holds_when_ambiguous():
    cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=72, correction="gated", window=10, kappa=1.0)
    # 10 forecasts, none resolved, no misses: hi = 10/10 >= alpha, lo = 0 < alpha -> ambiguous
    for k in range(10):
        cal.observe_bar(k, 0.0)
        cal.issue(k, 0.0)
    assert cal.current_correction(10) == 0.0
    cal_n = EarlyFeedbackCalibrator(alpha=0.1, horizon=72, correction="naive", window=10, kappa=1.0)
    for k in range(10):
        cal_n.observe_bar(k, 0.0)
        cal_n.issue(k, 0.0)
    assert cal_n.current_correction(10) < 0.0  # naive tightens on unresolved outcomes


def test_missing_bar_voids_without_credit():
    cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=3, eta=0.1)
    cal.observe_bar(0, 0.0)
    cal.issue(0, 0.0)
    cal.observe_bar(1, float("nan"))
    f = cal.forecasts[0]
    assert f.void and f.resolved and f.credited == 0.0 and cal.theta == 0.0 and cal.n_pending == 0


# ---------------------------------------------------------------- added in Phase 0 (2026-10-21)

def test_confirmed_miss_then_gap_resolves_as_miss_not_void():
    # ADR-003 / lemma1.md R2: a confirmed miss is certain whatever the missing bars contain.
    for integ in ("delayed", "when_known"):
        cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=3, eta=0.1, integrator=integ)
        cal.observe_bar(0, 0.0); cal.issue(0, 0.0)      # upper = exp(0) = 1
        cal.observe_bar(1, 5.0)                          # partial 5 > 1 -> certain miss
        cal.observe_bar(2, float("nan"))                 # gap AFTER confirmation
        f = cal.forecasts[0]
        assert f.resolved and f.err == 1 and not f.void and not f.y_known, integ
        assert math.isclose(f.credited, 0.1 * 0.9) and math.isclose(cal.theta, 0.1 * 0.9), integ
        assert cal.n_pending == 0


def test_gap_before_confirmation_voids_without_credit():
    for integ in ("delayed", "when_known"):
        cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=3, eta=0.1, integrator=integ)
        cal.observe_bar(0, 0.0); cal.issue(0, 0.0)
        cal.observe_bar(1, 0.5)                          # still below the bound
        cal.observe_bar(2, float("nan"))                 # gap BEFORE any confirmation
        f = cal.forecasts[0]
        assert f.void and f.resolved and f.err is None and f.y_known
        assert f.credited == 0.0 and cal.theta == 0.0 and cal.n_pending == 0


def test_telescoping_invariant_with_missing_bars():
    # (A4') of lemma1.md: void forecasts carry no credit; everything else credits exactly once.
    x = _sim(20_000, seed=6, shift_at=10_000)
    rng = np.random.default_rng(7)
    x[rng.choice(len(x), 40, replace=False)] = np.nan
    o = _origins(len(x) - 80)
    for integ in ("delayed", "when_known"):
        cal = run_series(x, o, _base(len(o), 72), alpha=0.1, horizon=72, eta=0.05, integrator=integ)
        assert cal.n_pending == 0
        counted = [f for f in cal.forecasts if not f.void]
        assert all(f.resolved and f.err in (0, 1) for f in counted)
        assert all(f.credited == 0.0 and f.err is None for f in cal.forecasts if f.void)
        assert sum(f.void for f in cal.forecasts) > 0
        expect = 0.05 * sum(f.err - 0.1 for f in counted)
        assert math.isclose(cal.theta - cal.theta0, expect, abs_tol=1e-9), integ


def test_issue_before_observe_is_rejected():
    # Event order assumed by Lemma A (A5): bar-k updates precede the issue at bar k.
    cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=12)
    cal.observe_bar(0, 0.0)
    with pytest.raises(AssertionError):
        cal.issue(1, 0.0)


def test_pending_count_bound_is_K_plus_1():
    # H = 72, s = 12 -> K = 5: at most 5 pending just before an issue and 6 just after (Lemma A).
    x = _sim(5_000, seed=8)
    cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=72, eta=0.01)
    before, after = [], []
    for k in range(len(x)):
        cal.observe_bar(k, float(x[k]))
        if k % STRIDE == 0 and 0 < k < len(x) - 80:
            before.append(cal.n_pending); cal.issue(k, -10.0); after.append(cal.n_pending)
    assert max(before) == 5 and max(after) == 6


def test_lemma1_bounds_hold_with_post_hoc_B():
    # Deterministic check of Lemma 1 (i)-(ii), docs/proofs/lemma1.md, with B = max|score| computed
    # post hoc so that (A1) holds by construction. Checked at every issue event and at the end.
    rng = np.random.default_rng(9)
    for trial in range(6):
        H, s = [(12, 12), (36, 12), (72, 12)][trial % 3]
        K = -(-H // s) - 1
        n = 6_000
        x = _sim(n, seed=100 + trial, shift_at=n // 2, shift=float(rng.choice([0.2, 5.0])))
        o = np.arange(s, n - H - 1, s)
        b = np.log(H * 1e-6) + 0.05 * rng.normal(0, 0.5, len(o)).cumsum()   # misspecified, wandering
        eta, cmax, alpha = 0.2, 0.3, 0.1
        for integ, corr in [("delayed", "gated"), ("when_known", "naive"), ("delayed", "expected")]:
            cal = run_series(x, o, b, alpha=alpha, horizon=H, eta=eta, integrator=integ,
                             correction=corr, window=24, kappa=2.0, cmax=cmax)
            fs = [f for f in cal.forecasts if not f.void]
            assert all(f.resolved for f in fs)
            y = np.array([x[f.issue_bar + 1: f.end_bar + 1].sum() for f in fs])
            sc = np.log(y) - np.array([f.base_log_upper for f in fs])
            B, C = float(np.abs(sc).max()), cmax
            assert abs(cal.theta0) <= B + C
            lo = -(B + C) - (K + 1) * eta * alpha
            hi = (B + C) + (K + 1) * eta * (1 - alpha)
            thetas = [f.theta for f in fs] + [cal.theta]
            assert min(thetas) >= lo - 1e-12 and max(thetas) <= hi + 1e-12, (integ, corr, H)
            errs = np.array([f.err for f in fs], dtype=float)
            T = np.arange(1, len(fs) + 1)
            dev = np.abs(np.cumsum(errs) / T - alpha)
            bound = 2 * (B + C) / (eta * T) + 2 * (K + 1) * max(alpha, 1 - alpha) / T
            assert np.all(dev <= bound + 1e-12), (integ, corr, H)


# ---------------------------------------------------------------- Phase 1/2 switches (gate decisions, 2026-10-21)

ALL_CONFIGS = [
    dict(integrator="delayed", correction="none"),
    dict(integrator="when_known", correction="none"),
    dict(integrator="when_known", correction="gated", window=24, tau=0.02),
    dict(integrator="when_known", correction="gated", window=24, tau=0.02, deadband="soft"),
    dict(integrator="delayed", correction="gated_resolved", window=24, tau=0.01),
    dict(integrator="when_known", correction="expected", window=24),
    dict(integrator="delayed", correction="naive", window=72),
]


def test_use_early_off_is_exact_negative_control_at_H_equals_stride():
    # Switch on/off must give bit-identical bounds for EVERY config when nothing can be pending (K = 0).
    x = _sim(20_000, seed=11, shift_at=10_000)
    o = _origins(len(x) - 20)
    b = _base(len(o), STRIDE)
    for cfg in ALL_CONFIGS:
        on = run_series(x, o, b, alpha=0.1, horizon=STRIDE, eta=0.05, kappa=2.0, use_early=True, **cfg)
        off = run_series(x, o, b, alpha=0.1, horizon=STRIDE, eta=0.05, kappa=2.0, use_early=False, **cfg)
        assert np.array_equal([f.upper for f in on.forecasts], [f.upper for f in off.forecasts]), cfg


def test_use_early_off_reduces_when_known_to_delayed_at_K5():
    x = _sim(30_000, seed=12, shift_at=15_000)
    o = _origins(len(x) - 80)
    b = _base(len(o), 72)
    for corr in ("none", "gated", "expected"):
        wk = run_series(x, o, b, alpha=0.1, horizon=72, eta=0.05, integrator="when_known",
                        correction=corr, window=24, use_early=False)
        de = run_series(x, o, b, alpha=0.1, horizon=72, eta=0.05, integrator="delayed",
                        correction=corr, window=24, use_early=False)
        assert np.array_equal([f.upper for f in wk.forecasts], [f.upper for f in de.forecasts]), corr
    # and with early information ON the two integrators differ at K = 5 (sanity)
    wk = run_series(x, o, b, alpha=0.1, horizon=72, eta=0.05, integrator="when_known", use_early=True)
    de = run_series(x, o, b, alpha=0.1, horizon=72, eta=0.05, integrator="delayed", use_early=True)
    assert not np.array_equal([f.upper for f in wk.forecasts], [f.upper for f in de.forecasts])


def test_gated_resolved_can_tighten_where_gated_cannot():
    # Calm window at K = 5, W = 24, alpha = 0.1: 5 pending unknown + 19 resolved covers.
    def build(corr):
        cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=72, correction=corr, window=24, kappa=1.0)
        for k in range(12 * 40):
            cal.observe_bar(k, 0.0)
            if k % 12 == 0:
                cal.issue(k, 0.0)
        cal.observe_bar(12 * 40, 0.0)   # at the next origin's bar: K = 5 pending just before the issue
        return cal
    g, g2 = build("gated"), build("gated_resolved")
    n, m, r, rm, pend = g.window_counts()
    assert n == 24 and len(pend) == 5 and r == 19 and m == 0
    assert g.current_correction(12 * 40) == 0.0          # infeasible: (0 + 5)/24 = 0.21 > 0.1
    assert g2.current_correction(12 * 40) < 0.0          # resolved-only rate 0/19 < 0.1


def test_soft_deadband_is_continuous_at_threshold():
    # Window: 10 resolved forecasts with 2 misses -> L = 0.2; alpha = 0.1, tau = 0.08 -> L - a = 0.1 > tau.
    def build(deadband):
        cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=1, correction="gated", window=10,
                                      kappa=1.0, tau=0.08, deadband=deadband)
        for k in range(10):
            cal.observe_bar(k, 1.0)
            cal.issue(k, -10.0 if k < 2 else 10.0)     # forecasts 0 and 1 get a tiny bound -> they miss
        cal.observe_bar(10, 1.0)                        # resolves forecast 9
        return cal
    hard, soft = build("hard"), build("soft")
    n, m, r, rm, pend = hard.window_counts()
    assert n == 10 and r == 10 and rm == 2 and m == 2 and not pend
    L = m / n                                           # 0.2: L - alpha = 0.1 > tau = 0.08 -> widen
    assert math.isclose(hard.current_correction(10), L - 0.1)
    assert math.isclose(soft.current_correction(10), L - 0.1 - 0.08)


def test_finalize_closes_tail_without_credit_except_certain_misses():
    cal = EarlyFeedbackCalibrator(alpha=0.1, horizon=5, eta=0.1, integrator="delayed")
    cal.observe_bar(0, 0.0); cal.issue(0, 0.0)          # will be confirmed (certain miss)
    cal.observe_bar(1, 5.0); cal.issue(1, 0.0)          # pending, unknown
    assert cal.n_pending == 2
    n = cal.finalize()
    a, b = cal.forecasts
    assert n == 2 and cal.n_pending == 0
    assert a.resolved and a.err == 1 and not a.void and not a.y_known and math.isclose(a.credited, 0.09)
    assert b.void and b.tail and b.err is None and b.credited == 0.0
    assert math.isclose(cal.theta, 0.09)


def test_window_feasibility_matches_adr004_table():
    assert pending_count(72, 12) == 5 and pending_count(288, 12) == 23 and pending_count(12, 12) == 0
    f = window_feasibility(24, 0.1, 0.0, 72, 12)
    assert f["K"] == 5 and f["P_calm"] == 5 and f["R_calm"] == 19 and not f["tighten_feasible"]
    assert window_feasibility(50, 0.1, 0.0, 72, 12)["tighten_feasible"] is False
    assert window_feasibility(51, 0.1, 0.0, 72, 12)["tighten_feasible"] is True
    assert window_feasibility(72, 0.05, 0.0, 72, 12)["tighten_feasible"] is False
    assert window_feasibility(24, 0.1, 0.0, 288, 12)["R_calm"] == 1
    assert window_feasibility(24, 0.1, 0.0, 288, 12)["min_window"] == 231
