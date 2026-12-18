"""Tests for src/evf/sim_runner.py: grid expansion and the equal-budget bake-off rule, panel construction
(origins, fit period, events, bases, DGP entries), the per-forecast table of one cell, the Lemma 1 gate check
and the negative-control identities (K = 0 twins; when_known/X[off] == delayed/X[off] at K = 5)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evf import sim_runner as R
from evf.calibration import pending_count, run_series
from evf.sim import realized_targets

STRIDE = 12
SMALL_STEP_UP = {"n_bursts": 2, "gap_days": (3.0, 5.0), "burst_days": (0.5, 1.5), "post_window_bars": 200}
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def panel():
    spec = R.PanelSpec("step_up", seed=1, horizon=72, level=0.9)
    return R.build_panel(spec, n_days=24, regime_cfg=SMALL_STEP_UP, bases=R.BASES,
                         base_cfg={"const": {"mult": 1.5}, "lagged_rv": {"lookback_bars": 288, "quantile_mult": 1.5}},
                         fit_days=2.0, burnin_days=1.0, n_mc=100)


# ---------------------------------------------------------------------------------------- grid
def test_default_grid_size_and_structure():
    g = R.calibrator_grid()
    assert len(g) == 429 and len(set(g)) == 429
    arms = pd.Series([s.arm for s in g]).value_counts()
    assert arms["delayed/none"] == 3 and arms["when_known/none[off]"] == 3          # eta only
    assert arms["delayed/resolved"] == 12 and arms["when_known/expected[off]"] == 12  # eta x offset x kappa
    assert arms["when_known/gated"] == 60 and arms["delayed/gated_resolved"] == 60    # x (hard@0 + 2 tau x 2 db)
    assert not any(s.deadband == "soft" and s.tau == 0.0 for s in g)
    assert all(s.tau == 0.0 and s.deadband == "hard" for s in g if s.correction in ("resolved", "naive", "expected"))
    g2 = R.calibrator_grid({"soft_at_tau0": True})
    assert len(g2) == 429 + 6 * 12                                                     # 6 gated arms x 12 (eta, W, kappa)


def test_grid_restriction_and_quick_subset():
    g = R.calibrator_grid({"eta": [0.02], "window_offset": [24], "kappa": [2.0], "tau": [0.0], "deadband": ["hard"]})
    assert len(g) == 14 and all(s.eta == 0.02 for s in g)
    assert {s.arm for s in g} == {a["integrator"] + "/" + a["correction"] + ("" if a.get("use_early", True) else "[off]")
                                  for a in R.DEFAULT_GRID["arms"]}


def test_full_grid_is_unequal_but_bakeoff_budget_is_equal():
    """CLAUDE.md rule 4 / ADR-004: the full expansion is deliberately unequal (robustness sweep), the bake-off
    subset entered in scripts/select_rule.py has the same number of configurations in every family."""
    full = R.family_sizes()
    assert full["delayed/none"] == 3 and full["delayed/resolved"] == 12 and full["when_known/gated"] == 60
    bo = R.family_sizes(R.bakeoff_grid({"calibrators": R.DEFAULT_GRID, "bakeoff": R.DEFAULT_BAKEOFF}), R.DEFAULT_BAKEOFF)
    assert set(bo) == set(R.DEFAULT_BAKEOFF["families"])                     # [off] twins are not contestants
    assert set(bo.values()) == {R.DEFAULT_BAKEOFF["budget"]} == {12}
    specs = R.bakeoff_specs(R.bakeoff_grid({"calibrators": R.DEFAULT_GRID, "bakeoff": R.DEFAULT_BAKEOFF}), R.DEFAULT_BAKEOFF)
    assert all(s.tau == 0.0 and s.deadband == "hard" for s in specs if s.correction in R.TAU_CORRECTIONS)
    assert sorted({s.eta for s in specs if not s.has_window}) == sorted(R.DEFAULT_BAKEOFF["eta_none"])
    # the merged grid still contains every configuration of the plain grid plus the extra 'none' etas
    merged = R.calibrator_grid(R.bakeoff_grid({"calibrators": R.DEFAULT_GRID, "bakeoff": R.DEFAULT_BAKEOFF}))
    assert set(R.calibrator_grid()) <= set(merged) and len(merged) == 429 + 3 * (12 - 3)


@pytest.mark.parametrize("name", ["sim_study.yaml", "sim_study_main.yaml"])
@pytest.mark.parametrize("quick", [False, True])
def test_study_configs_declare_an_equal_bakeoff_budget(name, quick):
    cfg = R.load_study_config(CONFIGS / name, quick=quick)
    bo = cfg["bakeoff"]
    sizes = R.family_sizes(R.bakeoff_grid(cfg), bo)
    assert set(sizes) == set(bo["families"]) and len(sizes) == 10, sizes
    assert set(sizes.values()) == {int(bo["budget"])}, (name, quick, sizes)
    assert cfg["metrics"]["recover"]["two_sided"] is False
    assert "step_up_hp" in cfg["regimes"] and R.dgp_family(cfg, "step_up_hp") == "step_up"
    assert R.sim_cfg_for(cfg, "step_up_hp")["garch_b"] == 0.948 and R.sim_cfg_for(cfg, "step_up")["garch_b"] == 0.93
    assert "family" not in R.regime_cfg_for(cfg, "step_up_hp") and "sim" not in R.regime_cfg_for(cfg, "step_up_hp")
    assert R.regime_cfg_for(cfg, "step_up_hp")["gap_days"] == R.regime_cfg_for(cfg, "step_up")["gap_days"]


def test_spec_window_naming_kwargs_and_round_trip():
    s = R.CalibratorSpec("when_known", "gated", 0.02, use_early=False, window_offset=24, kappa=2.0, tau=0.01, deadband="soft")
    assert s.arm == "when_known/gated[off]" and s.window(5) == 29 and s.window(23) == 47
    kw = s.calibrator_kwargs(0.1, 72, 5)
    assert kw == dict(alpha=0.1, horizon=72, eta=0.02, integrator="when_known", correction="gated", window=29,
                      kappa=2.0, tau=0.01, cmax=0.5, use_early=False, deadband="soft")
    assert R.spec_from_row(s.key()) == s
    n = R.CalibratorSpec("delayed", "none", 0.05)
    assert n.key()["window_offset"] == 0 and math.isnan(n.key()["kappa"]) and n.key()["deadband"] == ""
    assert R.spec_from_row(n.key()) == n
    assert s.reference() == R.CalibratorSpec("delayed", "none", 0.02)
    assert s.resolved_reference() == R.CalibratorSpec("delayed", "resolved", 0.02, window_offset=24, kappa=2.0)
    assert n.resolved_reference() == n
    with pytest.raises(ValueError):
        R.CalibratorSpec("delayed", "gated", 0.02, window_offset=0)
    with pytest.raises(ValueError):
        R.CalibratorSpec("delayed", "bogus", 0.02)


# -------------------------------------------------------------------------------------- panels
def test_panel_origins_fit_period_events_and_bases(panel):
    p, cfg = panel, panel.cfg
    first_event = int(p.path["events"]["start_bar"].min())
    assert p.fit_end_bar == min(2 * cfg.bars_per_day, first_event - 1)
    assert p.origins.min() >= p.fit_end_bar and np.all(p.origins % STRIDE == 0)
    assert np.all(np.diff(p.origins) == STRIDE) and p.origins.max() + 72 <= cfg.n_bars - 1
    assert p.K == pending_count(72, STRIDE) == 5 and p.alpha == pytest.approx(0.1)
    assert p.eval_mask.dtype == bool and p.eval_mask.shape == p.origins.shape
    assert np.array_equal(p.eval_mask, p.origins >= p.fit_end_bar + cfg.bars_per_day)
    assert p.regime.shape == p.origins.shape and np.array_equal(p.regime, p.path["regime"][p.origins])
    assert list(p.events.columns) == ["bar", "kind"] and set(p.events["kind"]) == {"up", "down"}
    assert len(p.events) == len(p.path["events"]) == 4
    assert set(p.bases) == set(R.BASES)
    for name, b in p.bases.items():
        assert b.shape == p.origins.shape and np.all(np.isfinite(b)), name
    assert np.array_equal(p.bases["oracle"], p.oracle_log_upper)
    assert np.allclose(p.bases["const"], math.log(1.5 * cfg.sigma2_calm * 72))
    assert np.ptp(p.bases["fitted_pre_shift"]) == 0.0 and np.ptp(p.bases["lagged_rv"]) > 0


def test_metric_events_mapping_and_empty():
    ev = pd.DataFrame({"type": ["jump", "down", "up", "spike"], "start_bar": [50, 30, 10, 70],
                       "end_bar": [50, 60, 20, 70], "mult": [1000.0, 1.0, 4.0, 1000.0]})
    m = R.metric_events(ev)
    assert list(m["bar"]) == [10, 30, 50, 70] and list(m["kind"]) == ["up", "down", "up", "up"]
    e = R.metric_events(ev.iloc[:0])
    assert len(e) == 0 and list(e.columns) == ["bar", "kind"]
    with pytest.raises(ValueError):
        R.metric_events(pd.DataFrame({"type": ["sideways"], "start_bar": [1]}))


def test_make_sim_config_converts_lists_and_rejects_bad_family():
    cfg = R.make_sim_config("step_up", 3, 40, {"garch_a": 0.02, "innovation": "t3"},
                            {"burst_days": [1, 2], "gap_days": [5, 6], "n_bursts": 1})
    assert cfg.seed == 3 and cfg.n_days == 40 and cfg.garch_a == 0.02 and cfg.innovation == "t3"
    assert cfg.regime.family == "step_up" and cfg.regime.burst_days == (1, 2)
    with pytest.raises(ValueError):
        R.PanelSpec("bogus", 0, 72, 0.9)
    with pytest.raises(ValueError):
        R.PanelSpec("none", 0, 72, 0.1)        # alpha passed where level is expected
    s = R.PanelSpec("step_up", 0, 72, 0.9)
    assert s.dgp == "step_up"                  # the DGP entry name defaults to the family
    s2 = R.PanelSpec("step_up", 0, 72, 0.9, dgp="step_up_hp")
    assert s2.family == "step_up" and s2.dgp == "step_up_hp"


def test_dgp_entry_with_sim_override_and_persistence_oracle():
    """A regimes entry with `family` / `sim` keys builds on that family with the SimConfig override; the
    persistence oracle is attached on request and written into the per-forecast table."""
    cfg = {"sim": {"garch_a": 0.05, "garch_b": 0.93, "burnin_bars": 500},
           "regimes": {"common": {"post_window_bars": 200},
                       "step_up": {"n_bursts": 2, "gap_days": [3.0, 5.0], "burst_days": [0.5, 1.5]},
                       "step_up_hp": {"family": "step_up", "sim": {"garch_b": 0.948}, "n_bursts": 2,
                                      "gap_days": [3.0, 5.0], "burst_days": [0.5, 1.5]}}}
    spec = R.PanelSpec(R.dgp_family(cfg, "step_up_hp"), 1, 72, 0.9, dgp="step_up_hp")
    p = R.build_panel(spec, n_days=24, sim_cfg=R.sim_cfg_for(cfg, "step_up_hp"), regime_cfg=R.regime_cfg_for(cfg, "step_up_hp"),
                      bases=["const"], fit_days=2.0, burnin_days=1.0, n_mc=100, persistence_oracle=True)
    assert p.cfg.garch_b == 0.948 and p.cfg.regime.family == "step_up" and p.cfg.regime.n_bursts == 2
    assert p.oracle_persist_log_upper is not None and p.oracle_persist_log_upper.shape == p.origins.shape
    # the two oracles agree where the target window is calm throughout and the clairvoyant one is wider at
    # calm origins whose window reaches into a burst (the persistence oracle freezes the calm multiplier)
    mult = p.path["mult"]
    win_max = np.array([mult[o + 1: o + 73].max() for o in p.origins])
    calm = (win_max == 1.0) & (mult[p.origins] == 1.0)
    ahead = (win_max > 1.0) & (mult[p.origins] == 1.0)
    assert calm.sum() > 20 and ahead.sum() >= 2
    assert np.mean(p.oracle_log_upper[ahead] - p.oracle_persist_log_upper[ahead]) > 0.1
    assert abs(np.mean(p.oracle_log_upper[calm] - p.oracle_persist_log_upper[calm])) < 0.1
    keys = R.cell_keys(p, "const", R.CalibratorSpec("delayed", "none", 0.02))
    assert keys["family"] == "step_up_hp" and keys["regime_family"] == "step_up"
    r = R.run_calibrator(p.x, p.origins, p.bases["const"], R.CalibratorSpec("delayed", "none", 0.02), 0.1, 72, STRIDE,
                         p.regime, p.oracle_log_upper, p.eval_mask, oracle_persist_log_upper=p.oracle_persist_log_upper)
    assert np.array_equal(r.fc["oracle_persist_log_upper"], p.oracle_persist_log_upper)
    # a plain entry is unchanged by the new keys
    assert R.dgp_family(cfg, "step_up") == "step_up" and R.sim_cfg_for(cfg, "step_up")["garch_b"] == 0.93
    p_plain = R.build_panel(R.PanelSpec("step_up", 1, 72, 0.9), n_days=24, sim_cfg=R.sim_cfg_for(cfg, "step_up"),
                            regime_cfg=R.regime_cfg_for(cfg, "step_up"), bases=["const"], fit_days=2.0, n_mc=100)
    assert p_plain.oracle_persist_log_upper is None and "oracle_persist_log_upper" not in R.run_calibrator(
        p_plain.x, p_plain.origins, p_plain.bases["const"], R.CalibratorSpec("delayed", "none", 0.02), 0.1, 72, STRIDE).fc.columns


# ---------------------------------------------------------------------------------------- runs
def test_run_calibrator_matches_run_series_and_target_convention(panel):
    p = panel
    spec = R.CalibratorSpec("when_known", "gated", 0.02, window_offset=24, kappa=2.0)
    r = R.run_calibrator(p.x, p.origins, p.bases["fitted_pre_shift"], spec, p.alpha, 72, STRIDE, p.regime,
                         p.oracle_log_upper, p.eval_mask)
    fc = r.fc
    for col in ("idx", "issue_bar", "end_bar", "base_log_upper", "theta", "correction", "log_upper", "y", "err",
                "void", "y_known", "detect_bar", "tail", "regime", "partial", "miss_known", "oracle_log_upper", "in_eval"):
        assert col in fc.columns, col
    assert len(fc) == p.origins.shape[0] and np.array_equal(fc["issue_bar"], p.origins)
    cal = run_series(p.x, p.origins, p.bases["fitted_pre_shift"], finalize_tail=True,
                     **spec.calibrator_kwargs(p.alpha, 72, p.K))
    assert np.array_equal(fc["log_upper"].to_numpy(), np.log([f.upper for f in cal.forecasts]))
    assert r.theta_final == cal.theta and cal.n_pending == 0
    full = ~fc["void"] & fc["y_known"]
    y = realized_targets(p.x, p.origins, 72)
    assert np.allclose(fc.loc[full, "y"], y[full.to_numpy()])
    assert np.array_equal(fc.loc[full, "err"].to_numpy(), (y[full.to_numpy()] > np.exp(fc.loc[full, "log_upper"])).astype(float))
    assert np.allclose(fc.loc[full, "partial"], fc.loc[full, "y"])
    assert np.array_equal(fc["in_eval"].to_numpy(), p.eval_mask) and np.array_equal(fc["regime"], p.regime)
    assert np.array_equal(fc["oracle_log_upper"], p.oracle_log_upper)
    assert fc["tail"].sum() <= p.K + 1
    keys = R.cell_keys(p, "fitted_pre_shift", spec)
    assert keys["window"] == 29 and keys["K"] == 5 and keys["base"] == "fitted_pre_shift" and keys["arm"] == "when_known/gated"
    with pytest.raises(ValueError):
        R.run_calibrator(p.x, p.origins, p.bases["const"][:-1], spec, p.alpha, 72, STRIDE)


def test_lemma1_check_passes_on_runs_and_flags_tampering(panel):
    p = panel
    for spec in (R.CalibratorSpec("delayed", "none", 0.05), R.CalibratorSpec("when_known", "naive", 0.2, window_offset=24, kappa=2.0),
                 R.CalibratorSpec("delayed", "expected", 0.1, window_offset=72, kappa=1.0)):
        r = R.run_calibrator(p.x, p.origins, p.bases["const"], spec, p.alpha, 72, STRIDE)
        chk = R.lemma1_check(r.fc, p.alpha, spec.eta, p.K, r.theta_final)
        assert chk["lemma_ok"] and chk["lemma_i_ok"] and chk["lemma_ii_ok"], (spec.label, chk)
        assert 0.0 <= chk["lemma_ii_max_ratio"] <= 1.0 and chk["B"] > 0
        assert chk["C"] == (0.0 if spec.correction == "none" else pytest.approx(r.fc["correction"].abs().max()))
    bad = r.fc.copy()
    bad.loc[bad.index[-1], "theta"] = chk["theta_hi"] + 1.0
    assert not R.lemma1_check(bad, p.alpha, spec.eta, p.K, r.theta_final)["lemma_i_ok"]
    bad = r.fc.copy()
    bad.loc[~bad["void"], "err"] = 1.0                                   # every forecast a miss: (ii) must fail
    # (ii) binds only when 2(B+C)/(eta T) is small: at eta = 10 the bound is < 0.9 from T ~ 15 on
    assert not R.lemma1_check(bad, p.alpha, 10.0, p.K, r.theta_final)["lemma_ii_ok"]
    big = R.CalibratorSpec("when_known", "gated", 10.0, window_offset=24, kappa=2.0)   # a real run at eta = 10
    rb = R.run_calibrator(p.x, p.origins, p.bases["const"], big, p.alpha, 72, STRIDE)
    assert R.lemma1_check(rb.fc, p.alpha, big.eta, p.K, rb.theta_final)["lemma_ok"]


def test_use_early_twins_identical_at_K0_and_differ_at_K5():
    spec0 = R.PanelSpec("step_up", seed=2, horizon=STRIDE, level=0.9)
    p0 = R.build_panel(spec0, n_days=24, regime_cfg=SMALL_STEP_UP, bases=["const"], fit_days=2.0, n_mc=100)
    assert p0.K == 0
    for s_on in R.calibrator_grid({"eta": [0.05], "window_offset": [24], "kappa": [2.0], "tau": [0.01], "deadband": ["soft"]}):
        if s_on.integrator != "when_known" or not s_on.use_early:
            continue
        s_off = R.CalibratorSpec(**{**s_on.__dict__, "use_early": False})
        s_del = R.CalibratorSpec(**{**s_on.__dict__, "integrator": "delayed"})
        a = R.run_calibrator(p0.x, p0.origins, p0.bases["const"], s_on, 0.1, STRIDE, STRIDE).fc
        b = R.run_calibrator(p0.x, p0.origins, p0.bases["const"], s_off, 0.1, STRIDE, STRIDE).fc
        c = R.run_calibrator(p0.x, p0.origins, p0.bases["const"], s_del, 0.1, STRIDE, STRIDE).fc
        assert np.array_equal(a["log_upper"].to_numpy(), b["log_upper"].to_numpy()), s_on.label
        # K = 0: nothing is pending at an issue, so the integrator choice cannot matter either (review M4)
        assert np.array_equal(a["log_upper"].to_numpy(), c["log_upper"].to_numpy()), s_on.label
    spec5 = R.PanelSpec("step_up", seed=2, horizon=72, level=0.9)
    p5 = R.build_panel(spec5, n_days=24, regime_cfg=SMALL_STEP_UP, bases=["const"], fit_days=2.0, n_mc=100)
    on = R.CalibratorSpec("when_known", "gated", 0.05, True, 24, 2.0)
    off = R.CalibratorSpec("when_known", "gated", 0.05, False, 24, 2.0)
    a = R.run_calibrator(p5.x, p5.origins, p5.bases["const"], on, 0.1, 72, STRIDE).fc
    b = R.run_calibrator(p5.x, p5.origins, p5.bases["const"], off, 0.1, 72, STRIDE).fc
    assert not np.array_equal(a["log_upper"].to_numpy(), b["log_upper"].to_numpy())


def test_off_twin_equals_delayed_with_early_masked_at_K5_and_none_off_is_a_sanity_twin():
    """The 2 x 2 channel decomposition (sim_runner docstring, review M4 / m17): with use_early=False both the
    credit and the window counts ignore early confirmations, so when_known/X[off] == delayed/X[off] at K = 5
    for every window rule X, while delayed/X (window sees early confirmations) differs; for X = none the
    [off] twin equals delayed/none itself (no window), at K = 5 as well as at K = 0."""
    spec5 = R.PanelSpec("step_up", seed=2, horizon=72, level=0.9)
    p5 = R.build_panel(spec5, n_days=24, regime_cfg=SMALL_STEP_UP, bases=["const", "lagged_rv"], fit_days=2.0, n_mc=100)
    assert p5.K == 5
    n_differ = 0
    for base in ("const", "lagged_rv"):
        b = p5.bases[base]
        for corr in ("gated", "gated_resolved", "expected", "none"):
            kw = {"window_offset": 24, "kappa": 2.0} if corr != "none" else {}
            wk_off = R.CalibratorSpec("when_known", corr, 0.05, use_early=False, **kw)
            dl_off = R.CalibratorSpec("delayed", corr, 0.05, use_early=False, **kw)
            dl_on = R.CalibratorSpec("delayed", corr, 0.05, use_early=True, **kw)
            u_wk = R.run_calibrator(p5.x, p5.origins, b, wk_off, 0.1, 72, STRIDE).fc["log_upper"].to_numpy()
            u_dl_off = R.run_calibrator(p5.x, p5.origins, b, dl_off, 0.1, 72, STRIDE).fc["log_upper"].to_numpy()
            u_dl_on = R.run_calibrator(p5.x, p5.origins, b, dl_on, 0.1, 72, STRIDE).fc["log_upper"].to_numpy()
            assert np.array_equal(u_wk, u_dl_off), (base, corr)                       # "neither" channel
            if corr == "none":
                assert np.array_equal(u_wk, u_dl_on), base                             # sanity twin (m17)
            else:
                n_differ += int(not np.array_equal(u_wk, u_dl_on))                     # "window only" differs
    assert n_differ > 0                                                               # the window channel is live at K = 5


# ============================================================ scripts/sim_study.py (H1 CI, D5, twins)
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REC = {"tol": 0.02, "window": 6, "max_origins": 100, "two_sided": False}


@pytest.fixture(scope="module")
def ss():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("sim_study_under_test", SCRIPTS / "sim_study.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _panel_runs(panel, specs):
    out = {}
    for s in specs:
        fc = R.run_calibrator(panel.x, panel.origins, panel.bases["const"], s, panel.alpha, 72, STRIDE,
                              panel.regime, panel.oracle_log_upper, panel.eval_mask).fc
        out[s] = fc[fc["in_eval"]].reset_index(drop=True)
    return out


def test_h1_block_uses_the_event_as_resampling_unit_and_suppresses_small_n(ss, panel):
    """Review B1: the CI is the percentile interval of the mean per-event difference over resamples of EVENTS
    (shared index), NaN below MIN_EVENTS_FOR_CI events; vs_off pairs the arm with its neither-channel twin."""
    from evf import metrics as M

    ours = R.CalibratorSpec("when_known", "gated", 0.05, True, 24, 2.0)
    ref, off = ours.reference(), R.CalibratorSpec("when_known", "gated", 0.05, False, 24, 2.0)
    runs = _panel_runs(panel, [ours, ref, off])
    fe, L = runs[ours], 20
    ev = pd.DataFrame({"bar": fe["issue_bar"].to_numpy()[5::30], "kind": "up"})
    n = len(M.excess_misses_after(fe, ev, L, panel.alpha))
    assert n >= 10
    idx = M.event_bootstrap_indices(n, 400, np.random.default_rng(3))
    out = ss.h1_block(fe, runs[ref], ev, L, panel.alpha, 24, idx, 0.95, REC, ref_off=runs[off])
    d = (M.excess_misses_after(fe, ev, L, panel.alpha)["excess"].to_numpy()
         - M.excess_misses_after(runs[ref], ev, L, panel.alpha)["excess"].to_numpy())
    assert out["n_up_events"] == n
    assert out["excess_diff_vs_none"] == pytest.approx(d.mean())
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    assert (out["excess_diff_lo"], out["excess_diff_hi"]) == pytest.approx((lo, hi))
    d_off = (M.excess_misses_after(fe, ev, L, panel.alpha)["excess"].to_numpy()
             - M.excess_misses_after(runs[off], ev, L, panel.alpha)["excess"].to_numpy())
    assert out["excess_diff_vs_off"] == pytest.approx(d_off.mean())
    lo, hi = np.percentile(d_off[idx].mean(axis=1), [2.5, 97.5])
    assert (out["excess_diff_off_lo"], out["excess_diff_off_hi"]) == pytest.approx((lo, hi))
    # fewer than MIN_EVENTS_FOR_CI events: the estimate is reported, the CI is not
    few = ss.h1_block(fe, runs[ref], ev.iloc[:4], L, panel.alpha, 24, M.event_bootstrap_indices(4, 400, 0), 0.95, REC,
                      ref_off=runs[off])
    assert few["n_up_events"] == 4 and np.isfinite(few["excess_diff_vs_none"]) and np.isfinite(few["excess_diff_vs_off"])
    assert np.isnan([few["excess_diff_lo"], few["excess_diff_hi"], few["excess_diff_off_lo"], few["excess_diff_off_hi"]]).all()
    # no index (suppressed upstream) and no twin: NaN CI / NaN vs_off, nothing raises
    bare = ss.h1_block(fe, runs[ref], ev, L, panel.alpha, 24, None, 0.95, REC)
    assert np.isnan([bare["excess_diff_lo"], bare["excess_diff_vs_off"]]).all() and bare["n_up_events"] == n
    # the arm paired with itself differs by exactly zero
    same = ss.h1_block(fe, fe, ev, L, panel.alpha, 24, idx, 0.95, REC)
    assert same["excess_diff_vs_none"] == 0.0 and (same["excess_diff_lo"], same["excess_diff_hi"]) == (0.0, 0.0)


def test_separate_same_kind_and_event_set_diagnostics(ss):
    ev = pd.DataFrame({"bar": [100, 150, 1000, 1900, 1950], "kind": ["up", "up", "down", "up", "down"]})
    kept, dropped = ss.separate_same_kind(ev, 864)
    assert dropped == 1 and kept["bar"].tolist() == [100, 1000, 1900, 1950]     # 150 is < 864 after the up at 100
    raw = pd.DataFrame({"type": ["up", "down", "up", "jump"], "start_bar": [1000, 1500, 5000, 9000],
                        "end_bar": [1400, 4999, 5100, 9000]})
    sets = {"dgp": ev, "expost_k2": pd.DataFrame({"bar": [1120, 1130, 3000, 5200, 5700, 9600], "kind": ["up"] * 6})}
    d = ss.event_set_diagnostics(raw, sets)["expost_k2"]
    # windows [1000, 1688], [5000, 5388], [9000, 9288]: in-burst = 1120, 1130, 5200; 3000 / 5700 / 9600 are not
    assert (d["n_up"], d["n_in_burst"], d["n_bursts"], d["n_bursts_detected"]) == (6, 3, 3, 2)
    assert d["median_lag_hours"] == pytest.approx(np.median([(1120 - 1000) / 12, (5200 - 5000) / 12]))
    assert "dgp" not in ss.event_set_diagnostics(raw, sets)


def test_h2_matched_width_interpolates_at_alpha_and_pairs_with_the_reference(ss):
    rows = []
    for arm, shift in (("delayed/none", 0.0), ("when_known/none", -0.5)):
        for eta, exc, w in ((0.01, 0.14, -9.0), (0.02, 0.11, -8.8), (0.05, 0.08, -8.4)):
            rows.append({"family": "step_up", "base": "const", "horizon": 72, "K": 5, "level": 0.9, "seed": 0,
                         "arm": arm, "integrator": arm.split("/")[0], "correction": "none", "use_early": True,
                         "window_offset": 0, "kappa": np.nan, "tau": np.nan, "deadband": "", "eta": eta,
                         "exceedance": exc, "mean_log_width": w + shift})
    h2 = ss.h2_matched_width(pd.DataFrame(rows))
    a = h2[h2["arm"] == "delayed/none"].iloc[0]
    assert a["width_at_alpha"] == pytest.approx(-8.8 + (0.10 - 0.11) / (0.08 - 0.11) * 0.4)     # between eta 0.02 and 0.05
    b = h2[h2["arm"] == "when_known/none"].iloc[0]
    assert b["width_diff_at_alpha"] == pytest.approx(-0.5) and (a["eta_lo"], a["eta_hi"]) == (0.02, 0.05)
    flat = h2.iloc[:0]
    assert ss.h2_table(flat) == "(no rows)"


def test_compact_table_is_grouped_by_base_and_the_oracle_is_not_pooled(ss):
    spec = R.CalibratorSpec("delayed", "none", 0.02)
    rows = []
    for base, exc in (("oracle", 0.77), ("const", 0.1), ("lagged_rv", 0.2)):
        for seed in (0, 1):
            rows.append({"family": "step_up", "base": base, "K": 5, "level": 0.9, "seed": seed, **spec.key(),
                         "exceedance": exc, "excess_diff_hi": -1.0 if base == "const" else 1.0, "excess_diff_vs_none": 0.0})
    txt = ss.compact_table(pd.DataFrame(rows), {"headline": {}})
    assert "--- base = const" in txt and "--- base = oracle" in txt and "--- base = lagged_rv" in txt
    pooled = txt.split("--- pooled over non-oracle bases")[1]
    assert "oracle" not in pooled.split("\n")[0] and "0.150" in pooled and "0.770" not in pooled
    assert "dexc_ci<0" in pooled and "n_cells" in pooled


def _tiny_cfg(horizon: int):
    cfg = R.load_study_config(CONFIGS / "sim_study.yaml", quick=True)
    cfg.update({"n_days": 40, "dgps": ["step_up"], "bases": ["const"], "store_forecasts": "none",
                "origins": {"fit_days": 2.0, "burnin_days": 1.0}, "horizons": [horizon], "levels": [0.9],
                "power": {"k_mult": [2.0, 3.0], "median_days": 3}})
    cfg["regimes"]["step_up"] = {"n_bursts": 8, "burst_mult": 4.0, "burst_days": [0.5, 1.0], "gap_days": [2.5, 3.0]}
    cfg["base_params"]["oracle"]["n_mc"] = 30
    cfg["metrics"]["bootstrap"]["n_boot"] = 200
    return cfg


@pytest.mark.parametrize("horizon", [STRIDE, 72])
def test_run_panel_shares_event_resamples_wires_d5_and_checks_the_twins(ss, monkeypatch, horizon):
    """End-to-end on a small panel: one event-resample index per event set per panel (not per cell), CI NaN iff
    < 5 events, D5 with the shared block index, K = 0 vs_off == 0, twin identities counted and passing."""
    calls = []
    real = ss.M.event_bootstrap_indices
    monkeypatch.setattr(ss.M, "event_bootstrap_indices", lambda n, b, rng: calls.append(n) or real(n, b, rng))
    cfg = _tiny_cfg(horizon)
    spec = R.PanelSpec("step_up", seed=0, horizon=horizon, level=0.9, stride=STRIDE, dgp="step_up")
    res = ss.run_panel((spec, cfg))
    rows = pd.DataFrame(res["summary"])
    grid = R.calibrator_grid(R.bakeoff_grid(cfg))
    assert len(rows) == len(grid) and rows["arm"].tolist() == [s.arm for s in grid]       # grid order restored
    assert len(calls) <= 3 < len(rows)                                                   # one index per event set
    n_by = {t: int(rows[f"n_up_events_{t}"].iloc[0]) for t in ("dgp", "expost_k2", "expost_k3")}
    assert max(n_by.values()) >= 5                                                       # the CI path is exercised
    assert rows["n_up_events"].iloc[0] == n_by["expost_k2"] and (rows["h1_event_set"] == "expost_k2").all()
    for tag, n in n_by.items():
        assert (rows[f"n_up_events_{tag}"] == n).all()                                   # same events in every cell
        for col in ("excess_diff_lo", "excess_diff_hi"):
            assert rows[f"{col}_{tag}"].notna().all() == (n >= 5) and rows[f"{col}_{tag}"].isna().all() == (n < 5)
    win = rows[rows["correction"] != "none"]
    assert win["d5_ci_shared"].all()                                                    # shared block index used
    both = (win["d5_n_pos"] > 0) & (win["d5_n_zero"] > 0)                              # the contrast needs both groups
    assert (both.any() or horizon == STRIDE) and np.isfinite(win.loc[both, ["d5_diff", "d5_diff_lo", "d5_diff_hi"]].to_numpy()).all()
    assert win.loc[~both, ["d5_diff_lo", "d5_diff_hi"]].isna().all().all()
    assert (win["d5_n_eligible"] == res["n_eval"] - 72).all()
    has_twin = rows["arm"].isin(["delayed/none", "when_known/none", "delayed/gated", "when_known/gated", "delayed/gated_resolved",
                                 "when_known/gated_resolved", "delayed/expected", "when_known/expected"])
    assert rows.loc[has_twin, "excess_diff_vs_off_dgp"].notna().all()
    assert rows.loc[~has_twin, "excess_diff_vs_off_dgp"].isna().all()                    # twins themselves, resolved, naive
    assert {"d6_all_gap_persist", "d4_post_up_exc_dgp", "d4_post_up_exc_expost_k3"} <= set(rows.columns)
    assert set(res["event_diag"]) == {"expost_k2", "expost_k3"} and res["event_diag"]["expost_k2"]["n_bursts"] >= 5
    tc, tf = res["twin_counts"], res["twin_failures"]
    assert not any(tf.values()) and tc["none_off"] > 0
    if horizon == STRIDE:                                                                # K = 0
        assert tc["k0_onoff"] > 0 and tc["k0_integrator"] > 0
        for tag in n_by:
            assert (rows.loc[has_twin, f"excess_diff_vs_off_{tag}"].dropna() == 0.0).all()
    assert res["profile"]["n_runs"] > 0 and res["profile"]["seconds_per_run"] > 0
