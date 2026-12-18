"""Tests for scripts/select_rule.py on a tiny synthetic sim_study summary with hand-chosen answers."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evf import sim_runner as R


@pytest.fixture(scope="module")
def sr():
    spec = importlib.util.spec_from_file_location("select_rule", ROOT / "scripts" / "select_rule.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BAKEOFF = {"budget": 2, "families": ["delayed/none", "when_known/gated", "delayed/resolved"],
           "restrict": {"tau": [0.0], "deadband": ["hard"]}, "eta_none": [0.01, 0.02], "coverage_tol": 0.01,
           "event_set": "expost_k2"}


def _row(spec: R.CalibratorSpec, base: str, seed: int, exc: float, score: float, excess: float, K: int = 5,
         level: float = 0.9, family: str = "step_up") -> dict:
    d = {"family": family, "regime_family": family, "base": base, "horizon": 72, "stride": 12, "K": K, "level": level,
         "alpha": 1 - level, "seed": seed, "window": spec.window(K) if spec.has_window else 0}
    d.update(spec.key())
    d.update({"exceedance": exc, "abs_dev": abs(exc - (1 - level)), "quantile_score_log": score, "mean_log_width": -9.0,
              "excess_mean": excess + 100.0, "excess_mean_expost_k2": excess, "n_up_events": 7})
    return d


@pytest.fixture(scope="module")
def summary():
    none1, none2 = R.CalibratorSpec("delayed", "none", 0.01), R.CalibratorSpec("delayed", "none", 0.02)
    none3 = R.CalibratorSpec("delayed", "none", 0.05)                            # outside eta_none: not a candidate
    g1 = R.CalibratorSpec("when_known", "gated", 0.02, window_offset=24, kappa=2.0)
    g2 = R.CalibratorSpec("when_known", "gated", 0.02, window_offset=72, kappa=2.0)
    g_soft = R.CalibratorSpec("when_known", "gated", 0.02, window_offset=24, kappa=2.0, tau=0.01, deadband="soft")
    r1 = R.CalibratorSpec("delayed", "resolved", 0.02, window_offset=24, kappa=2.0)
    r2 = R.CalibratorSpec("delayed", "resolved", 0.02, window_offset=72, kappa=2.0)
    off = R.CalibratorSpec("when_known", "gated", 0.02, use_early=False, window_offset=24, kappa=2.0)  # not a family
    rows = []
    for seed in (0, 1):
        # fitted_pre_shift: none2 is feasible and best in its family (none1 lower score but infeasible coverage)
        rows.append(_row(none1, "fitted_pre_shift", seed, exc=0.13, score=0.100, excess=5.0))
        rows.append(_row(none2, "fitted_pre_shift", seed, exc=0.104, score=0.120, excess=6.0))
        rows.append(_row(none3, "fitted_pre_shift", seed, exc=0.100, score=0.050, excess=0.0))   # would win if allowed
        # gated: exact tie on score, broken by excess (g2 has fewer excess misses) -> g2 wins
        rows.append(_row(g1, "fitted_pre_shift", seed, exc=0.098, score=0.110, excess=3.0))
        rows.append(_row(g2, "fitted_pre_shift", seed, exc=0.097, score=0.110, excess=2.0))
        rows.append(_row(g_soft, "fitted_pre_shift", seed, exc=0.100, score=0.010, excess=0.0))  # restricted out
        rows.append(_row(off, "fitted_pre_shift", seed, exc=0.100, score=0.010, excess=0.0))     # twin, not a family
        # resolved: seed 0 feasible and overall best; seed 1 both infeasible -> family has no winner in seed 1
        if seed == 0:
            rows.append(_row(r1, "fitted_pre_shift", seed, exc=0.105, score=0.105, excess=4.0))
            rows.append(_row(r2, "fitted_pre_shift", seed, exc=0.106, score=0.130, excess=4.5))
        else:
            rows.append(_row(r1, "fitted_pre_shift", seed, exc=0.125, score=0.090, excess=4.0))
            rows.append(_row(r2, "fitted_pre_shift", seed, exc=0.080, score=0.095, excess=4.5))
        # oracle base: absurdly good scores that must never be selected or pooled
        for s in (none1, none2, g1, g2, r1, r2):
            rows.append(_row(s, "oracle", seed, exc=0.100, score=0.001, excess=0.0))
        # a second cell (K = 0) where gated wins in both seeds
        rows.append(_row(none2, "fitted_pre_shift", seed, exc=0.100, score=0.200, excess=1.0, K=0))
        rows.append(_row(g1, "fitted_pre_shift", seed, exc=0.100, score=0.150, excess=1.0, K=0))
        rows.append(_row(r1, "fitted_pre_shift", seed, exc=0.100, score=0.160, excess=1.0, K=0))
    return pd.DataFrame(rows)


def test_bakeoff_rows_apply_families_restrict_eta_none_and_drop_oracle(sr, summary):
    cand = sr.bakeoff_rows(summary, BAKEOFF)
    assert set(cand["base"]) == {"fitted_pre_shift"}
    assert set(cand["arm"]) == set(BAKEOFF["families"])
    assert not ((cand["arm"] == "delayed/none") & (cand["eta"] == 0.05)).any()
    assert not ((cand["deadband"] == "soft") | (cand["tau"] > 0)).any()
    per_family = cand[cand["K"] == 5].groupby(["arm", "seed"]).size()
    assert set(per_family) == {2}                                               # equal budget per family
    with_oracle = sr.bakeoff_rows(summary, BAKEOFF, exclude_oracle=False)
    assert "oracle" in set(with_oracle["base"])


def test_within_family_selection_feasibility_and_tie_break(sr, summary):
    res = sr.run_selection(summary, BAKEOFF, tol=0.01)
    assert res["excess_col"] == "excess_mean_expost_k2"
    w = res["winners"]
    assert "oracle" not in set(w["base"])
    k5 = w[w["K"] == 5].set_index(["arm", "seed"])
    # none: the lower-score none1 is outside the coverage tolerance -> none2 wins in both seeds
    for seed in (0, 1):
        assert k5.loc[("delayed/none", seed), "eta"] == 0.02 and k5.loc[("delayed/none", seed), "feasible"]
        assert k5.loc[("delayed/none", seed), "n_candidates"] == 2 and k5.loc[("delayed/none", seed), "n_feasible"] == 1
        # gated: tie on score broken by fewer excess misses (W = K + 72)
        assert k5.loc[("when_known/gated", seed), "window_offset"] == 72 and k5.loc[("when_known/gated", seed), "tie_broken"]
        assert k5.loc[("when_known/gated", seed), "excess"] == 2.0
    # resolved: feasible in seed 0, nothing within tolerance in seed 1 (fallback = closest coverage)
    assert k5.loc[("delayed/resolved", 0), "feasible"] and k5.loc[("delayed/resolved", 0), "window_offset"] == 24
    assert not k5.loc[("delayed/resolved", 1), "feasible"] and np.isnan(k5.loc[("delayed/resolved", 1), "score"])
    assert "W=K+72" in k5.loc[("delayed/resolved", 1), "fallback_label"]          # exc 0.080 is closer than 0.125
    assert k5.loc[("delayed/resolved", 1), "fallback_abs_dev"] == pytest.approx(0.02)


def test_overall_winner_and_seed_consistency(sr, summary):
    res = sr.run_selection(summary, BAKEOFF, tol=0.01)
    ov = res["overall"].set_index(["K", "seed"])
    # K = 5: seed 0 -> resolved (0.105 < 0.110 < 0.120); seed 1 -> gated (resolved has no feasible config)
    assert ov.loc[(5, 0), "winner_arm"] == "delayed/resolved" and ov.loc[(5, 0), "runner_up_arm"] == "when_known/gated"
    assert ov.loc[(5, 0), "score_margin"] == pytest.approx(0.005)
    assert ov.loc[(5, 1), "winner_arm"] == "when_known/gated" and ov.loc[(5, 1), "n_families_feasible"] == 2
    assert ov.loc[(0, 0), "winner_arm"] == "when_known/gated" and ov.loc[(0, 1), "winner_arm"] == "when_known/gated"
    cons = res["consistency"].set_index("K")
    assert not cons.loc[5, "holds_in_every_seed"] and cons.loc[0, "holds_in_every_seed"]
    assert cons.loc[5, "winner_by_seed"] == "0:delayed/resolved, 1:when_known/gated"
    fam = sr.family_report(res["winners"])
    g = fam[(fam["K"] == 5) & (fam["arm"] == "when_known/gated")].iloc[0]
    assert g["n_feasible"] == 2 and g["modal_share"] == 1.0 and "W=K+72" in g["modal_config"]
    r = fam[(fam["K"] == 5) & (fam["arm"] == "delayed/resolved")].iloc[0]
    assert r["n_cells"] == 2 and r["n_feasible"] == 1
    ovr = sr.overall_report(res["overall"], res["consistency"]).set_index("K")
    assert ovr.loc[0, "modal_winner"] == "when_known/gated" and ovr.loc[0, "frac_cells_holding_in_every_seed"] == 1.0
    assert ovr.loc[5, "frac_cells_holding_in_every_seed"] == 0.0


def test_main_writes_selection_files_and_markdown(sr, summary, tmp_path):
    run = tmp_path / "sim_study_test"
    run.mkdir()
    summary.to_csv(run / "summary.csv", index=False)
    (run / "meta.json").write_text('{"config": {"bakeoff": ' + pd.Series(BAKEOFF).to_json() + "}}")
    assert sr.main(["--run", str(run)]) == 0
    sel = pd.read_csv(run / "selection.csv")
    assert set(sel["arm"]) == set(BAKEOFF["families"]) and "oracle" not in set(sel["base"])
    assert (run / "selection_overall.csv").exists() and (run / "selection_consistency.csv").exists()
    md = (run / "selection.md").read_text()
    assert "## Winner per family" in md and "holds_in_every_seed" in md and "delayed/resolved" in md
    assert "NO configuration within the coverage tolerance: 1" in md
    # --config overrides the recorded rule; a looser tolerance makes every family feasible in every seed
    sel2_dir = tmp_path / "out2"
    assert sr.main(["--run", str(run), "--tol", "0.03", "--out", str(sel2_dir)]) == 0
    sel2 = pd.read_csv(sel2_dir / "selection.csv")
    assert sel2["feasible"].all()


def test_bakeoff_subset_of_the_real_configs_is_equal_per_family(sr):
    """The script's row filter and sim_runner.bakeoff_specs agree on the real study configs."""
    for name in ("sim_study.yaml", "sim_study_main.yaml"):
        cfg = R.load_study_config(ROOT / "configs" / name)
        specs = R.calibrator_grid(R.bakeoff_grid(cfg))
        rows = pd.DataFrame([{**s.key(), "base": "fitted_pre_shift", "family": "step_up", "K": 5, "level": 0.9,
                              "alpha": 0.1, "seed": 0, "exceedance": 0.1, "quantile_score_log": 0.1, "excess_mean": 0.0}
                             for s in specs])
        cand = sr.bakeoff_rows(rows, cfg["bakeoff"])
        sizes = cand.groupby("arm").size().to_dict()
        assert sizes == R.family_sizes(R.bakeoff_grid(cfg), cfg["bakeoff"])
        assert set(sizes.values()) == {int(cfg["bakeoff"]["budget"])}


def test_identical_families_are_flagged_as_decided_by_name(sr):
    """At K = 0 every window family issues the same bounds: the 'winner' is picked by arm name and the report
    must say so instead of presenting it as a finding."""
    g1 = R.CalibratorSpec("when_known", "gated", 0.02, window_offset=24, kappa=2.0)
    r1 = R.CalibratorSpec("delayed", "resolved", 0.02, window_offset=24, kappa=2.0)
    rows = []
    for seed in (0, 1):
        for s in (g1, r1):
            rows.append(_row(s, "fitted_pre_shift", seed, exc=0.100, score=0.150, excess=1.0, K=0))
    res = sr.run_selection(pd.DataFrame(rows), BAKEOFF, tol=0.01)
    ov = res["overall"]
    assert ov["decided_by_name"].all() and (ov["n_tied"] == 2).all()
    assert (ov["winner_arm"] == "delayed/resolved").all()                         # alphabetical, not evidence
    assert res["consistency"]["n_decided_by_name"].iloc[0] == 2
    assert sr.overall_report(ov, res["consistency"])["frac_decided_by_name"].iloc[0] == 1.0
    md = sr.markdown_report(res["winners"], ov, res["consistency"], BAKEOFF, 0.01, res["excess_col"], "t")
    assert "n_decided_by_name" in md and "not evidence" in md
    # a real excess difference breaks the tie on substance, not by name
    rows[1]["excess_mean_expost_k2"] = 0.5                                        # seed 0: resolved has fewer excess misses
    res2 = sr.run_selection(pd.DataFrame(rows), BAKEOFF, tol=0.01)
    assert not res2["overall"].set_index("seed").loc[0, "decided_by_name"]
