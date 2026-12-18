"""Tests for src/evf/sim.py: reproducibility, oracle coverage, anti-leakage of the bases, regime/event
consistency with the sigma2 path, shapes, and alignment with the calibrator's target convention."""
import math

import numpy as np
import pandas as pd
import pytest

from evf.calibration import run_series
from evf.sim import (
    EVENT_COLUMNS,
    EVENT_TYPES,
    FAMILIES,
    REGIME_LABELS,
    DGPState,
    RegimeSpec,
    SimConfig,
    base_const,
    base_fitted_pre_shift,
    base_lagged_rv,
    conformal_rank,
    dgp_state,
    draw_innovations,
    effective_dof,
    garch_next,
    garch_recursion,
    hourly_origins,
    oracle_log_quantile,
    oracle_path,
    realized_targets,
    regime_schedule,
    simulate_path,
)

H = 72
STRIDE = 12

# Small schedules so every family fits into a few simulated days.
SMALL_SPECS = {
    "none": {},
    "step_up": {"n_bursts": 3, "gap_days": (3.0, 5.0), "burst_days": (0.5, 1.5), "post_window_bars": 200},
    "step_down": {"plateau_start_days": 5.0, "plateau_days": 5.0, "post_window_bars": 200},
    "jumps": {"n_jumps": 3, "post_window_bars": 200},
    "slow_drift": {"drift_start_days": 3.0, "drift_days": 5.0, "drift_hold_days": 2.0},
    "heavy": {},
}


def _cfg(family: str, n_days: int = 30, seed: int = 1, **kw) -> SimConfig:
    spec = dict(SMALL_SPECS[family], family=family)
    spec.update({k: kw.pop(k) for k in list(kw) if k in RegimeSpec.__dataclass_fields__})
    return SimConfig(n_days=n_days, seed=seed, regime=RegimeSpec(**spec), **kw)


# ------------------------------------------------------------------------------------------ shapes
@pytest.mark.parametrize("family", FAMILIES)
def test_shapes_labels_and_events(family):
    cfg = _cfg(family)
    p = simulate_path(cfg)
    T = cfg.n_bars
    assert T == 30 * 288
    for key in ("x", "sigma2", "h", "eps2", "mult", "spike", "regime"):
        assert p[key].shape == (T,), key
    assert np.all(p["x"] >= 0) and np.all(np.isfinite(p["x"]))
    assert np.all(p["sigma2"] > 0) and np.all(p["h"] > 0)
    assert np.allclose(p["sigma2"], p["mult"] * p["h"])
    assert np.allclose(p["x"], p["sigma2"] * p["eps2"] + p["spike"])
    assert set(np.unique(p["regime"])) <= set(REGIME_LABELS)
    ev = p["events"]
    assert isinstance(ev, pd.DataFrame) and list(ev.columns) == list(EVENT_COLUMNS)
    assert set(ev["type"]) <= set(EVENT_TYPES)
    if len(ev):
        assert ev["start_bar"].is_monotonic_increasing
        assert np.all((ev["start_bar"] >= 0) & (ev["end_bar"] >= ev["start_bar"]) & (ev["end_bar"] <= T - 1))
    assert p["dof"] == effective_dof(cfg)


# --------------------------------------------------------------------------------- reproducibility
def test_reproducible_from_seed():
    cfg = _cfg("step_up", seed=3)
    a, b = simulate_path(cfg), simulate_path(cfg)
    for key in ("x", "sigma2", "h", "eps2", "mult", "spike"):
        assert np.array_equal(a[key], b[key]), key
    assert np.array_equal(a["regime"], b["regime"])
    pd.testing.assert_frame_equal(a["events"], b["events"])
    c = simulate_path(_cfg("step_up", seed=4))
    assert not np.array_equal(a["x"], c["x"])
    assert not a["events"].equals(c["events"])  # the calendar is seed-dependent too


def test_schedule_depends_on_seed_only_not_on_innovation_rng():
    cfg = _cfg("step_up", seed=5)
    a = simulate_path(cfg, np.random.default_rng(100))
    b = simulate_path(cfg, np.random.default_rng(200))
    assert np.array_equal(a["mult"], b["mult"]) and np.array_equal(a["regime"], b["regime"])
    pd.testing.assert_frame_equal(a["events"], b["events"])
    assert not np.array_equal(a["x"], b["x"])
    s = regime_schedule(cfg)
    assert np.array_equal(s.mult, a["mult"]) and np.array_equal(s.regime, a["regime"])


# --------------------------------------------------------------------------------------- GARCH core
def test_garch_recursion_matches_reference_and_next_state():
    rng = np.random.default_rng(0)
    eps2 = rng.standard_normal(500) ** 2
    omega, a, b, h0 = 1e-7, 0.05, 0.9, 2e-6
    h = garch_recursion(omega, a, b, h0, eps2)
    ref = [h0]
    for k in range(499):
        ref.append(omega + a * ref[-1] * eps2[k] + b * ref[-1])
    assert np.allclose(h, ref, rtol=0, atol=1e-18)
    cfg = SimConfig(n_days=1, garch_a=a, garch_b=b, sigma2_calm=omega / (1 - a - b))
    assert np.allclose(garch_next(cfg, h[:-1], eps2[:-1]), h[1:])


def test_iid_special_case_recovers_pilot_dgp():
    cfg = _cfg("step_up", garch_a=0.0, garch_b=0.0, burnin_bars=0, sigma2_calm=1e-6, n_days=40)
    p = simulate_path(cfg)
    assert np.all(p["h"] == 1e-6)
    assert np.allclose(p["sigma2"], 1e-6 * p["mult"])
    # realised variance ratio burst/calm is close to burst_mult (loose: t5 squared has variance 8)
    burst, calm = p["mult"] > 1, p["mult"] == 1
    ratio = p["x"][burst].mean() / p["x"][calm].mean()
    assert burst.sum() > 500 and 3.0 < ratio < 5.0, ratio


def test_innovations_are_standardised_and_t3_is_heavier():
    rng = np.random.default_rng(1)
    n = 400_000
    for dof in (None, 5.0):
        e = draw_innovations(dof, n, rng)
        assert abs(e.var() - 1.0) < 0.03
    heavy, light = draw_innovations(3.0, n, rng), draw_innovations(5.0, n, rng)
    # P(|eps| > 6) is 1.9e-3 for standardised t3 vs 5.7e-4 for t5 (ratio 3.3): ~760 vs ~230 hits at n = 4e5
    assert np.mean(np.abs(heavy) > 6) > 2 * np.mean(np.abs(light) > 6)
    with pytest.raises(ValueError):
        draw_innovations(2.0, 10, rng)


# ------------------------------------------------------------------------- regimes vs sigma2 path
def test_step_up_events_and_labels_match_mult():
    cfg = _cfg("step_up", n_days=40, seed=7)
    spec = cfg.regime
    p = simulate_path(cfg)
    ev, mult, lab = p["events"], p["mult"], p["regime"]
    ups, downs = ev[ev.type == "up"], ev[ev.type == "down"]
    assert len(ups) == len(downs) == spec.n_bursts
    elevated = np.zeros(cfg.n_bars, bool)
    W = spec.post_window_bars
    for u, d in zip(ups.itertuples(), downs.itertuples()):
        s, e = int(u.start_bar), int(u.end_bar)
        n_b = e - s + 1
        assert spec.burst_days[0] * 288 - 1 <= n_b <= spec.burst_days[1] * 288 + 1
        assert np.all(mult[s: e + 1] == spec.burst_mult)
        assert set(lab[s: e + 1]) <= {"post_up", "burst"}
        assert np.all(lab[s: s + min(W, n_b)] == "post_up")
        assert np.all(lab[s + W: e + 1] == "burst")
        elevated[s: e + 1] = True
        assert int(d.start_bar) == e + 1
        assert np.all(lab[e + 1: e + 1 + W] == "post_down")
        assert np.all(mult[int(d.start_bar): int(d.end_bar) + 1] == 1.0)
    assert np.array_equal(elevated, mult > 1)
    assert set(lab[~elevated]) <= {"calm", "post_down"}
    gaps = np.diff(np.r_[0, ups.start_bar.to_numpy()]) if len(ups) == 1 else (ups.start_bar.to_numpy()[1:] - downs.start_bar.to_numpy()[:-1])
    assert np.all(gaps >= spec.gap_days[0] * 288 - 1) and np.all(gaps <= spec.gap_days[1] * 288 + 1)
    assert np.allclose(p["sigma2"][elevated] / p["h"][elevated], spec.burst_mult)


def test_step_up_fill_mode_and_zero_bursts():
    cfg = _cfg("step_up", n_days=60, n_bursts=None)
    p = simulate_path(cfg)
    assert (p["events"].type == "up").sum() >= 5
    assert int(p["events"].end_bar.max()) == cfg.n_bars - 1
    q = simulate_path(_cfg("step_up", n_bursts=0))
    assert len(q["events"]) == 0 and np.all(q["mult"] == 1) and np.all(q["regime"] == "calm")


def test_step_down_plateau_then_drop():
    cfg = _cfg("step_down", n_days=20)
    spec = cfg.regime
    p = simulate_path(cfg)
    ev = p["events"]
    assert list(ev.type) == ["up", "down"]
    s, e = int(ev.start_bar[0]), int(ev.end_bar[0])
    assert s == round(spec.plateau_start_days * 288) and e - s + 1 == round(spec.plateau_days * 288)
    assert np.all(p["mult"][s: e + 1] == spec.plateau_mult)
    assert np.all(p["mult"][:s] == 1) and np.all(p["mult"][e + 1:] == 1)
    W = spec.post_window_bars
    assert np.all(p["regime"][s: s + W] == "post_up") and np.all(p["regime"][s + W: e + 1] == "burst")
    assert np.all(p["regime"][e + 1: e + 1 + W] == "post_down") and np.all(p["regime"][e + 1 + W:] == "calm")
    assert np.all(p["regime"][:s] == "calm")
    assert int(ev.start_bar[1]) == e + 1 and int(ev.end_bar[1]) == cfg.n_bars - 1


def test_jumps_variance_and_additive_modes():
    for mode, kind in (("variance", "jump"), ("additive", "spike")):
        cfg = _cfg("jumps", jump_mode=mode, seed=11)
        spec = cfg.regime
        p = simulate_path(cfg)
        ev = p["events"]
        assert len(ev) == spec.n_jumps and set(ev.type) == {kind}
        bars = ev.start_bar.to_numpy()
        assert np.array_equal(bars, ev.end_bar.to_numpy())
        assert np.all(np.diff(bars) > spec.post_window_bars)
        mask = np.zeros(cfg.n_bars, bool)
        mask[bars] = True
        if mode == "variance":
            assert np.all(p["mult"][mask] == spec.jump_mult) and np.all(p["mult"][~mask] == 1)
            assert np.all(p["spike"] == 0)
            assert np.allclose(p["sigma2"][mask], spec.jump_mult * p["h"][mask])
        else:
            assert np.all(p["mult"] == 1)
            assert np.all(p["spike"][mask] == spec.jump_mult * cfg.sigma2_calm) and np.all(p["spike"][~mask] == 0)
            assert np.all(p["x"][mask] >= spec.jump_mult * cfg.sigma2_calm)
        is_jump = p["regime"] == "jump"
        expect = np.zeros(cfg.n_bars, bool)
        for b in bars:
            expect[b: b + spec.post_window_bars] = True
        assert np.array_equal(is_jump, expect)
        assert set(p["regime"][~is_jump]) == {"calm"}


def test_slow_drift_is_log_linear_and_labelled():
    cfg = _cfg("slow_drift", n_days=20)
    spec = cfg.regime
    p = simulate_path(cfg)
    ev = p["events"]
    assert list(ev.type) == ["up", "down"]
    s0, d = int(ev.start_bar[0]), round(spec.drift_days * 288)
    hd = round(spec.drift_hold_days * 288)
    logm = np.log(p["mult"])
    assert np.all(logm[:s0] == 0)
    up = logm[s0: s0 + d]
    assert np.allclose(np.diff(up), math.log(spec.drift_mult) / d) and math.isclose(up[-1], math.log(spec.drift_mult))
    assert np.allclose(logm[s0 + d: s0 + d + hd], math.log(spec.drift_mult))
    down = logm[s0 + d + hd: s0 + 2 * d + hd]
    assert np.allclose(np.diff(down), -math.log(spec.drift_mult) / d) and down[-1] == 0.0
    assert np.all(logm[s0 + 2 * d + hd:] == 0)
    lab = p["regime"]
    assert np.all(lab[s0: s0 + d] == "drift") and np.all(lab[s0 + d + hd: s0 + 2 * d + hd] == "drift")
    assert np.all(lab[s0 + d: s0 + d + hd] == "burst") and np.all(lab[:s0] == "calm") and np.all(lab[s0 + 2 * d + hd:] == "calm")
    assert int(ev.end_bar[0]) == s0 + d - 1 and int(ev.start_bar[1]) == s0 + d + hd


def test_heavy_family_uses_t3_and_none_is_calm():
    cfg = _cfg("heavy")
    assert effective_dof(cfg) == 3.0
    p = simulate_path(cfg)
    assert p["innovation"] == "t3" and np.all(p["regime"] == "heavy") and np.all(p["mult"] == 1)
    q = simulate_path(_cfg("none"))
    assert q["innovation"] == "t5" and np.all(q["regime"] == "calm") and len(q["events"]) == 0
    assert simulate_path(_cfg("none", innovation="normal"))["dof"] is None


def test_schedules_that_do_not_fit_raise():
    with pytest.raises(ValueError, match="step_up"):
        regime_schedule(SimConfig(n_days=10, regime=RegimeSpec(family="step_up")))
    with pytest.raises(ValueError, match="step_down"):
        regime_schedule(SimConfig(n_days=10, regime=RegimeSpec(family="step_down")))
    with pytest.raises(ValueError, match="slow_drift"):
        regime_schedule(SimConfig(n_days=10, regime=RegimeSpec(family="slow_drift")))
    with pytest.raises(ValueError):
        RegimeSpec(family="bogus")
    with pytest.raises(ValueError):
        SimConfig(n_days=1, garch_a=0.5, garch_b=0.5)


# ------------------------------------------------------------------------------------------- oracle
def test_conformal_rank():
    assert conformal_rank(400, 0.9) == 361 and conformal_rank(400, 0.95) == 381
    assert conformal_rank(19, 0.95) == 19
    with pytest.raises(ValueError):
        conformal_rank(10, 0.95)


@pytest.mark.parametrize("level", [0.90, 0.95])
def test_oracle_coverage_on_stationary_garch(level):
    """Non-overlapping origins: the exceedance indicators are uncorrelated given the oracle is exact, so the
    binomial SE applies. Realised coverage must be within 2 SE of 1 - alpha over >= 3000 origins."""
    cfg = SimConfig(n_days=760, seed=0)
    p = simulate_path(cfg)
    o = np.arange(H, cfg.n_bars - H, H)
    assert o.size >= 3000
    q = oracle_path(cfg, p, o, H, level)
    y = realized_targets(p["x"], o, H)
    cov = np.mean(y <= np.exp(q))
    se = math.sqrt(level * (1 - level) / o.size)
    assert abs(cov - level) <= 2 * se, (cov, level, se)


def test_oracle_coverage_on_shift_dgps():
    """The oracle knows the calendar, so coverage also holds across bursts and jumps (3 SE, fewer origins)."""
    for family, kw in (("step_up", {"n_bursts": None, "gap_days": (2.0, 4.0), "burst_days": (0.5, 2.0)}),
                       ("jumps", {"n_jumps": 20})):
        cfg = _cfg(family, n_days=400, seed=2, **kw)
        p = simulate_path(cfg)
        o = np.arange(H, cfg.n_bars - H, H)
        q = oracle_path(cfg, p, o, H, 0.9)
        y = realized_targets(p["x"], o, H)
        cov = np.mean(y <= np.exp(q))
        assert abs(cov - 0.9) <= 3 * math.sqrt(0.09 / o.size), (family, cov)
        assert len(p["events"]) >= 20


def test_oracle_scalar_matches_vectorised_on_one_origin_and_state_fields():
    cfg = _cfg("step_up", n_days=40)
    p = simulate_path(cfg)
    k = int(p["events"].start_bar[0]) - 30          # window straddles the first burst start
    st = dgp_state(p, k, H)
    assert isinstance(st, DGPState) and st.bar == k and st.h == p["h"][k] and st.eps2 == p["eps2"][k]
    assert np.array_equal(st.mult_future, p["mult"][k + 1: k + 1 + H]) and st.mult_future.max() == 4.0
    a = oracle_log_quantile(cfg, st, H, 0.9, np.random.default_rng(9), n_mc=200)
    b = oracle_path(cfg, p, np.array([k]), H, 0.9, np.random.default_rng(9), n_mc=200)
    assert a == b[0]
    # clairvoyant oracle sees the burst inside the window: wider than the persistence oracle
    c = oracle_path(cfg, p, np.array([k]), H, 0.9, np.random.default_rng(9), n_mc=200, clairvoyant=False)
    assert b[0] > c[0] + 0.3


def test_oracle_uses_only_state_at_origin_not_realised_future():
    cfg = _cfg("none", n_days=5)
    p = simulate_path(cfg)
    o = hourly_origins(cfg.n_bars, H)
    ref = oracle_path(cfg, p, o, H, 0.9, np.random.default_rng(3), n_mc=100)
    j = 20
    k = int(o[j])
    bad = dict(p)
    for key in ("x", "h", "eps2"):
        arr = p[key].copy()
        arr[k + 1:] *= 50.0
        bad[key] = arr
    pert = oracle_path(cfg, bad, o, H, 0.9, np.random.default_rng(3), n_mc=100)
    assert np.array_equal(ref[: j + 1], pert[: j + 1])
    assert not np.array_equal(ref[j + 1:], pert[j + 1:])
    # persistence and clairvoyant oracles coincide when nothing is scheduled inside the window
    same = oracle_path(cfg, p, o[:5], H, 0.9, np.random.default_rng(4), n_mc=100, clairvoyant=False)
    assert np.array_equal(same, oracle_path(cfg, p, o[:5], H, 0.9, np.random.default_rng(4), n_mc=100))
    with pytest.raises(ValueError):
        oracle_path(cfg, p, np.array([cfg.n_bars - H]), H, 0.9, n_mc=100)


# -------------------------------------------------------------------------------------------- bases
def _bases(p, o, fit_end):
    return {
        "const": base_const(p, o, H, 0.9, calm_sigma2=1e-6, mult=1.5),
        "fitted": base_fitted_pre_shift(p, o, H, 0.9, fit_end_bar=fit_end),
        "lagged": base_lagged_rv(p, o, H, 0.9, lookback_bars=288, quantile_mult=1.5),
    }


def test_bases_anti_leakage():
    cfg = _cfg("step_up", n_days=40, seed=8)
    p = simulate_path(cfg)
    fit_end = int(p["events"].start_bar[0]) - 1
    o = hourly_origins(cfg.n_bars, H)
    o = o[o >= fit_end]
    ref = _bases(p, o, fit_end)
    for j in (0, 50, len(o) // 2, len(o) - 2):
        k = int(o[j])
        x = p["x"].copy()
        x[k + 1:] = x[k + 1:] * 37.0 + 1e-3        # perturb every bar strictly after the origin
        pert = _bases({"x": x}, o, fit_end)
        for name in ref:
            assert pert[name].shape == o.shape
            assert np.array_equal(ref[name][: j + 1], pert[name][: j + 1]), (name, j)
    # positive control: the lagged-RV base does use the origin bar itself
    x = p["x"].copy()
    x[int(o[50])] *= 1000.0
    assert base_lagged_rv({"x": x}, o, H, 0.9, 288, 1.5)[50] != ref["lagged"][50]
    with pytest.raises(ValueError):
        base_fitted_pre_shift(p, hourly_origins(cfg.n_bars, H), H, 0.9, fit_end_bar=fit_end)


def test_base_values():
    cfg = _cfg("none", n_days=10)
    p = simulate_path(cfg)
    o = hourly_origins(cfg.n_bars, H)
    x = p["x"]
    c = base_const(p, o, H, 0.9, 1e-6, 1.5)
    assert np.all(c == math.log(1.5e-6 * H))
    fit_end = 1500
    f = base_fitted_pre_shift(p, o[o >= fit_end], H, 0.9, fit_end)
    ys = np.array([x[t + 1: t + 1 + H].sum() for t in range(fit_end - H + 1)])
    assert np.allclose(f, np.quantile(np.log(ys), 0.9)) and f.shape == o[o >= fit_end].shape
    lb = base_lagged_rv(p, o, H, 0.9, 288, 1.5)
    k = int(o[40])
    assert math.isclose(lb[40], math.log(1.5 * x[k - 287: k + 1].mean() * H))
    k0 = int(o[0])                                   # fewer than lookback bars available
    assert math.isclose(lb[0], math.log(1.5 * x[: k0 + 1].mean() * H))
    # all bases are finite and roughly on the scale of log Y
    for arr in (c, f, lb):
        assert np.all(np.isfinite(arr)) and -20 < arr.mean() < 0


def test_hourly_origins_and_realized_targets():
    o = hourly_origins(1000, H)
    assert o[0] == STRIDE and np.all(np.diff(o) == STRIDE) and o[-1] + H <= 999 and o[-1] + STRIDE + H > 999
    assert np.array_equal(hourly_origins(1000, H, first=0)[:2], [0, 12])
    x = np.arange(1000, dtype=float)
    y = realized_targets(x, o, H)
    assert math.isclose(y[0], x[o[0] + 1: o[0] + 1 + H].sum())
    with pytest.raises(ValueError):
        realized_targets(x, np.array([1000 - H]), H)


# ------------------------------------------------------------------------------ calibrator alignment
def test_oracle_base_through_calibrator_matches_target_convention():
    """run_series with no integrator and no correction issues u = exp(oracle); its err must equal
    1{Y > u} with Y over bars (k, k+H] and its exceedance must sit near alpha."""
    cfg = SimConfig(n_days=60, seed=5)
    p = simulate_path(cfg)
    o = hourly_origins(cfg.n_bars, H)
    base = oracle_path(cfg, p, o, H, 0.9, n_mc=200)
    cal = run_series(p["x"], o, base, alpha=0.1, horizon=H, integrator="none", correction="none")
    assert cal.n_pending == 0
    err = np.array([f.err for f in cal.forecasts])
    y = realized_targets(p["x"], o, H)
    assert np.array_equal(err, (y > np.exp(base)).astype(int))
    assert abs(err.mean() - 0.1) < 0.03
