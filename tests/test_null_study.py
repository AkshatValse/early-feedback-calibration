"""Light tests for scripts/null_study.py: config / grid plumbing (null_study.window_offset, methods review m7),
the across-seed compact summary (t-interval over seed means, single-seed fallback; m6) and the profiling
summary (m11). No panels are simulated here."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "sim_study.yaml"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


NS = _load("null_study", ROOT / "scripts" / "null_study.py")
R = NS.R


@pytest.fixture(scope="module")
def cfg_full() -> dict:
    return R.load_study_config(CONFIG)


@pytest.fixture(scope="module")
def cfg_quick() -> dict:
    return R.load_study_config(CONFIG, quick=True)


# ------------------------------------------------------------------------------- config plumbing
def test_null_grid_reads_window_offset_from_the_null_study_section(cfg_full, cfg_quick):
    offs = [int(w) for w in cfg_full["null_study"]["window_offset"]]
    assert 19 in offs and 24 in offs                                        # m7: 19 -> W = 24 at K = 5
    grid = NS.null_grid(cfg_full)
    assert sorted({s.window_offset for s in grid if s.has_window}) == sorted(offs)
    assert all(s.window(5) == 24 for s in grid if s.has_window and s.window_offset == 19)
    n_none = sum(1 for s in grid if not s.has_window)
    assert n_none == 3 * len(cfg_full["calibrators"]["eta"])              # the three 'none' arms vary over eta only
    base = R.calibrator_grid(cfg_full["calibrators"])
    n_window_base = len(base) - n_none
    assert len(grid) - n_none == n_window_base * len(offs) // len(cfg_full["calibrators"]["window_offset"])
    # --quick keeps a two-offset null grid while the main grid is restricted to one offset
    assert cfg_quick["null_study"]["window_offset"] == [19, 24] and cfg_quick["calibrators"]["window_offset"] == [24]
    assert sorted({s.window_offset for s in NS.null_grid(cfg_quick) if s.has_window}) == [19, 24]
    # without the key the grid's own list is used
    cfg2 = dict(cfg_full)
    cfg2["null_study"] = {k: v for k, v in cfg_full["null_study"].items() if k != "window_offset"}
    assert NS.null_grid_cfg(cfg2)["window_offset"] == cfg_full["calibrators"]["window_offset"]
    assert len(NS.null_grid(cfg2)) == len(base)


def test_null_headline_covers_every_null_offset(cfg_quick):
    hl = NS.null_headline(cfg_quick)
    assert hl["window_offset"] == [19, 24] and hl["eta"] == cfg_quick["headline"]["eta"]
    s19 = R.CalibratorSpec("delayed", "gated", 0.02, window_offset=19, kappa=2.0)
    assert R.in_subset(s19, hl) and not R.in_subset(s19, cfg_quick["headline"])
    assert R.in_subset(R.CalibratorSpec("delayed", "none", 0.02), hl)
    cfg2 = dict(cfg_quick)
    cfg2["null_study"] = {"dgp": "none", "base": "oracle", "horizons": [72]}
    assert NS.null_headline(cfg2) == cfg_quick["headline"]


# --------------------------------------------------------------------------- across-seed summary
def _fake_summary(seeds, offsets=(19, 24), K=5, level=0.9) -> pd.DataFrame:
    """A null_summary.csv-like frame: delayed/none and delayed/gated (kappa 2, tau 0, hard) at eta 0.02, one
    row per seed and offset; mean_c = 0.05 + 0.01 seed + 0.001 offset with +-0.01 bootstrap bounds."""
    rows = []
    for seed in seeds:
        for arm, corr in (("delayed/none", "none"), ("delayed/gated", "gated")):
            for w in ((0,) if corr == "none" else offsets):
                mc = 0.0 if corr == "none" else 0.05 + 0.01 * seed + 0.001 * w
                wd = 0.0 if corr == "none" else 0.02 + 0.02 * seed
                rows.append({"family": "none", "base": "oracle", "horizon": 72, "stride": 12, "K": K, "level": level,
                             "alpha": 1 - level, "seed": seed, "arm": arm, "integrator": "delayed", "correction": corr,
                             "use_early": True, "eta": 0.02, "window_offset": w,
                             "kappa": np.nan if corr == "none" else 2.0, "tau": np.nan if corr == "none" else 0.0,
                             "deadband": "" if corr == "none" else "hard", "cmax": 0.5, "window": 0 if w == 0 else K + w,
                             "n": 4000, "mean_c": mc, "mean_c_lo": mc - 0.01, "mean_c_hi": mc + 0.01,
                             "p_cpos": 0.0 if corr == "none" else 0.4, "p_cpos_lo": 0.35, "p_cpos_hi": 0.45, "p_cneg": 0.0,
                             "width_diff": wd, "width_diff_lo": wd - 0.005, "width_diff_hi": wd + 0.005,
                             "width_diff_theta_only": 0.0, "gap_oracle": -0.03, "gap_oracle_lo": -0.05, "gap_oracle_hi": -0.01,
                             "exceedance": 0.1, "exceedance_lo": 0.09, "exceedance_hi": 0.11, "exceedance_ref": 0.1,
                             "oracle_exceedance": 0.09, "lemma_ii_max_ratio": 0.1, "lemma_ok": True, "seconds": 0.1})
    return pd.DataFrame(rows)


def test_t_interval_edge_cases():
    m, lo, hi = NS.t_interval([1.0, np.nan, 3.0], 0.95)
    half = stats.t.ppf(0.975, 1) * np.std([1.0, 3.0], ddof=1) / np.sqrt(2)
    assert m == 2.0 and lo == pytest.approx(2.0 - half) and hi == pytest.approx(2.0 + half)
    m1, lo1, hi1 = NS.t_interval([1.0], 0.95)
    assert m1 == 1.0 and np.isnan(lo1) and np.isnan(hi1)
    assert all(np.isnan(v) for v in NS.t_interval([], 0.95))
    assert all(np.isnan(v) for v in NS.t_interval([np.nan], 0.95))


def test_compact_summary_t_interval_over_seed_means(cfg_quick):
    s = _fake_summary([0, 1, 2])
    g = NS.compact_summary(s, cfg_quick)
    assert len(g) == 3 and list(g["arm"]) == ["delayed/none", "delayed/gated", "delayed/gated"]   # none first, offsets ascending
    assert list(g["window_offset"]) == [0, 19, 24] and list(g["window"]) == [0, 24, 29]
    row = g[(g["arm"] == "delayed/gated") & (g["window_offset"] == 19)].iloc[0]
    vals = np.array([0.05 + 0.01 * k + 0.019 for k in (0, 1, 2)])
    half = stats.t.ppf(0.975, 2) * vals.std(ddof=1) / np.sqrt(3)
    assert row["n_seeds"] == 3 and row["ci"] == "t95_over_3_seed_means"
    assert row["mean_c"] == pytest.approx(vals.mean())
    assert row["mean_c_lo"] == pytest.approx(vals.mean() - half) and row["mean_c_hi"] == pytest.approx(vals.mean() + half)
    wd = np.array([0.02, 0.04, 0.06])
    half_w = stats.t.ppf(0.975, 2) * wd.std(ddof=1) / np.sqrt(3)
    assert row["width_diff"] == pytest.approx(0.04) and row["width_diff_lo"] == pytest.approx(0.04 - half_w)
    none = g[g["arm"] == "delayed/none"].iloc[0]
    assert none["mean_c"] == 0.0 and none["mean_c_lo"] == 0.0 and none["mean_c_hi"] == 0.0 and none["n_seeds"] == 3
    assert "p_cneg_lo" not in g.columns and "lemma_ii_max_ratio" in g.columns
    text = NS.compact_table(s, cfg_quick)
    assert "W-K" in text and "dwidth_vs_none" in text and "delayed/gated" in text
    assert NS.compact_table(s.iloc[:0], cfg_quick) == "(no rows)"


def test_compact_summary_single_seed_falls_back_to_within_seed_bounds(cfg_quick):
    s = _fake_summary([0])
    g = NS.compact_summary(s, cfg_quick)
    row = g[(g["arm"] == "delayed/gated") & (g["window_offset"] == 24)].iloc[0]
    assert row["n_seeds"] == 1 and row["ci"] == "block_bootstrap_within_seed0"
    assert row["mean_c_lo"] == pytest.approx(row["mean_c"] - 0.01) and row["mean_c_hi"] == pytest.approx(row["mean_c"] + 0.01)
    assert row["exceedance_lo"] == 0.09 and row["exceedance_hi"] == 0.11


def test_compact_summary_rejects_duplicate_rows_per_seed(cfg_quick):
    s = pd.concat([_fake_summary([0]), _fake_summary([0])], ignore_index=True)
    with pytest.raises(ValueError):
        NS.compact_summary(s, cfg_quick)


def test_compact_by_seed_and_m0_reference(cfg_quick):
    s = _fake_summary([0, 1])
    by = NS.compact_by_seed(s, cfg_quick)
    assert len(by) == 2 * 3 and set(by["seed"]) == {0, 1}
    assert by.columns[:6].tolist() == ["level", "K", "arm", "window_offset", "window", "seed"]
    assert {"mean_c", "mean_c_lo", "mean_c_hi", "width_diff_lo"} <= set(by.columns)
    m0 = NS.m0_reference(s, cfg_quick)
    assert list(m0["window"]) == [24, 29] and m0["n_seeds"].tolist() == [2, 2] and list(m0["eta"]) == [0.02, 0.02]
    assert m0.iloc[0]["mean_c"] == pytest.approx(np.mean([0.069, 0.079]))
    assert NS.m0_reference(s.iloc[:0], cfg_quick).empty


# -------------------------------------------------------------------------------------- profiling
def test_profiling_summary_and_line():
    log = [{"seed": 0, "horizon": 72, "level": 0.9, "seconds": 10.0, "oracle_seconds": 2.0, "n_eval": 100,
            "n_runs": 4, "calibrator_seconds": 2.0, "calibrator_seconds_max": 0.8},
           {"seed": 0, "horizon": 288, "level": 0.9, "seconds": 20.0, "oracle_seconds": 4.0, "n_eval": 100,
            "n_runs": 6, "calibrator_seconds": 3.0, "calibrator_seconds_max": 0.6}]
    prof = NS.profiling_summary(log, workers=2)
    assert prof["calibrator_runs"] == 10 and prof["calibrator_seconds_per_run_mean"] == pytest.approx(0.5)
    assert prof["calibrator_seconds_per_run_max"] == 0.8 and prof["panel_seconds_mean"] == 15.0
    assert prof["panel_seconds_max"] == 20.0 and prof["oracle_seconds_mean"] == 3.0 and prof["workers"] == 2
    line = NS.profiling_line(prof)
    assert "s/run" in line and "10 calibrator runs" in line
    assert NS.profiling_summary([], 1)["n_panels"] == 0 and NS.profiling_line({"n_panels": 0}) == "profiling: no panels"
