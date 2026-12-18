#!/usr/bin/env python
"""Null over-widening statistic D9 (docs/phase_plan.md task 2.8; docs/phase0_review.md M0 / D9; H3).

Shift-free DGP (family `none`, stationary GARCH) with the ORACLE base (calibrated by construction), K in
{5, 23} (H = 72 / 288 at stride 12), both levels, the calibrator grid of configs/sim_study.yaml with the
window offsets of its `null_study.window_offset` list (the grid's own list when that key is absent).
Offset 19 is in that list so that W = K + 19 = 24 at K = 5 reproduces the fixed-W = 24 setting behind the
Phase 0 review's M0 number (E[c] ~ +0.05 at kappa = 2; methods review m7).

For every configuration: E[c], P(c > 0), P(c < 0), mean log width relative to c == 0 (delayed/none at the
same eta, closed loop; and the theta-only bound of the same run, open loop) and relative to the oracle
(log u - log u_oracle), exceedance, all with stationary block-bootstrap CIs over the evaluation origins
using the SAME blocks for every method of a panel (within-seed CIs; one row per cell in null_summary.csv).
This is the primary H3 statistic.

Across seeds (methods review m6): the compact table and null_compact.csv give, per (level, K, arm, W - K),
the mean over seeds and a t-interval over the SEED MEANS (t_{n-1} quantile at metrics.bootstrap.ci_level,
sd with ddof = 1). With a single seed the within-seed block-bootstrap bounds are shown instead; the `ci`
column of the CSV names which. Per-seed rows (with their block-bootstrap bounds) go to
null_compact_by_seed.csv. Per-seed bootstrap bounds are never averaged over seeds: that number is a
confidence interval for nothing.

Outputs under --out/<run_id>/: null_summary.csv (one row per cell), null_compact.csv,
null_compact_by_seed.csv, panels.csv (per-panel timings), forecasts.parquet (headline subset; everything in
--quick), figures/d9_null.pdf, summary.txt, meta.json (config, seed, git SHA, and `profiling`: seconds per
calibrator run and per panel; methods review m11). Prints the compact table.

Usage:
    .venv/bin/python scripts/null_study.py --config configs/sim_study.yaml --seed 0 --out results [--quick]
                                           [--workers N]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evf.metrics as M
import evf.sim_runner as R

ARM_ORDER = ["delayed/none", "when_known/none", "when_known/none[off]", "delayed/resolved", "delayed/naive",
             "delayed/gated", "when_known/gated", "when_known/gated[off]", "delayed/gated_resolved",
             "when_known/gated_resolved", "when_known/gated_resolved[off]", "delayed/expected",
             "when_known/expected", "when_known/expected[off]"]
OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
FC_COLUMNS = ["family", "base", "horizon", "K", "level", "seed", "arm", "integrator", "correction", "use_early",
              "eta", "window_offset", "window", "kappa", "tau", "deadband", "cmax", "idx", "issue_bar", "end_bar",
              "base_log_upper", "theta", "correction_c", "log_upper", "oracle_log_upper", "y", "err", "void",
              "y_known", "tail", "detect_bar", "partial", "miss_known", "regime", "in_eval"]
#: Statistics of the compact table. BOOT_STATS carry within-seed block-bootstrap bounds (<stat>_lo / _hi) in
#: null_summary.csv and get the t-interval over seed means in the compact table.
COMPACT_STATS = ["mean_c", "p_cpos", "width_diff", "gap_oracle", "exceedance", "p_cneg",
                 "width_diff_theta_only", "exceedance_ref", "oracle_exceedance", "lemma_ii_max_ratio"]
BOOT_STATS = ("mean_c", "p_cpos", "width_diff", "gap_oracle", "exceedance")
COMPACT_KEYS = ["level", "K", "arm", "window_offset"]


# ------------------------------------------------------------------------------- config plumbing
def null_grid_cfg(cfg: dict) -> dict:
    """Grid mapping of the null study: cfg['calibrators'] with window_offset replaced by the
    null_study.window_offset list when that list is given (methods review m7; W = K + offset)."""
    g = dict(cfg["calibrators"])
    offs = (cfg.get("null_study") or {}).get("window_offset")
    if offs:
        g["window_offset"] = [int(w) for w in offs]
    return g


def null_grid(cfg: dict) -> list[R.CalibratorSpec]:
    """The calibrator configurations of the null study (evf.sim_runner.calibrator_grid on null_grid_cfg)."""
    return R.calibrator_grid(null_grid_cfg(cfg))


def null_headline(cfg: dict) -> dict:
    """Headline subset of the null study: cfg['headline'] with its window_offset list replaced by the
    null-study offsets, so every offset of the null grid (19 included) reaches the table and the figure."""
    hl = dict(cfg.get("headline") or {})
    offs = (cfg.get("null_study") or {}).get("window_offset")
    if offs and "window_offset" in hl:
        hl["window_offset"] = [int(w) for w in offs]
    return hl


# --------------------------------------------------------------------------- within-seed statistics
def boot_ci(v: np.ndarray, idx: np.ndarray, ci_level: float) -> tuple[float, float]:
    """Percentile CI of the mean of `v` (NaN-aware) over the resampled rows `idx`."""
    b = np.nanmean(v[idx], axis=1)
    q = [100 * (1 - ci_level) / 2, 100 * (1 + ci_level) / 2]
    lo, hi = np.nanpercentile(b, q)
    return float(lo), float(hi)


def d9_row(fc: pd.DataFrame, ref_none: pd.DataFrame, idx: np.ndarray, alpha: float, cmax: float,
           ci_level: float) -> dict[str, Any]:
    """D9 statistics of one run with shared-block bootstrap CIs (all on the evaluation rows)."""
    fe = fc[fc["in_eval"]].reset_index(drop=True)
    rn = ref_none[ref_none["in_eval"]].reset_index(drop=True)
    row: dict[str, Any] = {}
    d9 = M.d9_null_stats(fe, rn)
    row.update({k: d9[k] for k in ("n", "mean_c", "p_cpos", "p_cneg", "p_czero", "mean_log_width", "exceedance",
                                   "exceedance_ref", "mean_log_width_ref", "width_diff")})
    row["width_diff_theta_only"] = M.d9_null_stats(fe)["width_diff"]
    d6 = M.d6_oracle_gap(fe)
    row["gap_oracle"] = float(d6.loc["all", "mean_gap"])
    row["oracle_exceedance"] = float(d6.loc["all", "oracle_exceedance"])
    d1 = M.d1_c_profile(fe, cmax, by=None)
    row["p_cap"] = float(d1.loc["all", "p_cap"]) if "all" in d1.index else float("nan")
    row["theta_mean"] = float(fe["theta"].mean())
    v = ~fe["void"].to_numpy(dtype=bool)
    c = fe["correction"].to_numpy(dtype=float)
    lw, lw_ref = fe["log_upper"].to_numpy(dtype=float), rn["log_upper"].to_numpy(dtype=float)
    err = np.where(v, fe["err"].to_numpy(dtype=float), np.nan)
    gap = lw - fe["oracle_log_upper"].to_numpy(dtype=float)
    series = {"mean_c": np.where(v, c, np.nan), "p_cpos": np.where(v, (c > M.EPS).astype(float), np.nan),
              "width_diff": np.where(v, lw - lw_ref, np.nan), "gap_oracle": np.where(v, gap, np.nan),
              "exceedance": err}
    for k, s in series.items():
        row[f"{k}_lo"], row[f"{k}_hi"] = boot_ci(s, idx, ci_level)
    return row


def fc_rows(fc: pd.DataFrame, keys: dict) -> pd.DataFrame:
    out = fc.rename(columns={"correction": "correction_c"}).copy()
    for k, v in keys.items():
        if k not in ("stride", "alpha"):
            out[k] = v
    for col in FC_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out = out[FC_COLUMNS]
    for col in ("family", "base", "arm", "integrator", "correction", "deadband", "regime"):
        out[col] = out[col].astype(str)
    return out


def run_panel(job: tuple[R.PanelSpec, dict]) -> dict:
    spec, cfg = job
    t0 = time.perf_counter()
    ns, bp, mcfg = cfg["null_study"], cfg["base_params"], cfg["metrics"]
    base = ns["base"]
    dgp = str(ns["dgp"])
    sim_cfg = R.sim_cfg_for(cfg, dgp) if hasattr(R, "sim_cfg_for") else cfg["sim"]
    panel = R.build_panel(spec, int(cfg["n_days"]), sim_cfg, R.regime_cfg_for(cfg, dgp), bases=[base],
                          base_cfg=bp, fit_days=float(cfg["origins"]["fit_days"]),
                          burnin_days=float(cfg["origins"]["burnin_days"]), n_mc=int(bp["oracle"]["n_mc"]),
                          clairvoyant=bool(bp["oracle"].get("clairvoyant", True)))
    specs = null_grid(cfg)
    headline = null_headline(cfg)
    boot = mcfg["bootstrap"]
    n_eval = int(panel.eval_mask.sum())
    rng = np.random.default_rng([spec.seed, 5, spec.horizon, round(spec.level * 1000)])
    idx = M.stationary_block_bootstrap_indices(n_eval, min(int(boot["block"]), n_eval), int(boot["n_boot"]), rng)
    b = panel.bases[base]
    cache: dict[R.CalibratorSpec, R.RunResult] = {}

    def run(s: R.CalibratorSpec) -> R.RunResult:
        if s not in cache:
            cache[s] = R.run_calibrator(panel.x, panel.origins, b, s, panel.alpha, spec.horizon, spec.stride,
                                        panel.regime, panel.oracle_log_upper, panel.eval_mask)
        return cache[s]

    refs = {s.reference() for s in specs}
    for s in refs:
        run(s)
    store = cfg.get("store_forecasts", "headline")
    rows, frames = [], []
    calib_seconds: list[float] = []
    for s in specs:
        r = run(s)
        keys = R.cell_keys(panel, base, s)
        row = dict(keys)
        row.update(d9_row(r.fc, cache[s.reference()].fc, idx, panel.alpha, s.cmax, float(boot["ci_level"])))
        row.update(R.lemma1_check(r.fc, panel.alpha, s.eta, panel.K, r.theta_final))
        row["seconds"] = r.seconds
        calib_seconds.append(float(r.seconds))
        rows.append(row)
        if store == "all" or (store == "headline" and R.in_subset(s, headline)):
            frames.append(fc_rows(r.fc, keys))
        if s not in refs:
            del cache[s]
    return {"spec": spec, "rows": rows, "frames": frames, "seconds": time.perf_counter() - t0,
            "oracle_seconds": panel.seconds["oracle"], "panel_seconds": dict(panel.seconds), "n_eval": n_eval,
            "n_runs": len(calib_seconds), "calibrator_seconds": float(sum(calib_seconds)),
            "calibrator_seconds_max": float(max(calib_seconds)) if calib_seconds else 0.0}


# ---------------------------------------------------------------------------- across-seed summaries
def t_interval(values, ci_level: float) -> tuple[float, float, float]:
    """(mean, lo, hi) of a t_{n-1} interval for the mean of `values` at `ci_level` (NaN dropped; sd with
    ddof = 1). lo = hi = NaN when fewer than two values remain; all three NaN when none."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    if v.size < 2:
        return m, float("nan"), float("nan")
    half = float(stats.t.ppf(0.5 + ci_level / 2.0, v.size - 1) * v.std(ddof=1) / math.sqrt(v.size))
    return m, m - half, m + half


def seed_summary(s: pd.DataFrame, keys: list[str], stat_cols: list[str], ci_level: float,
                 boot_stats: tuple[str, ...] = BOOT_STATS) -> pd.DataFrame:
    """One row per `keys` group: n_seeds, the mean over seeds of every statistic and, for `boot_stats`, a
    t-interval over the seed means (<stat>_lo / _hi). A single-seed group falls back to that seed's
    within-seed block-bootstrap bounds (its own <stat>_lo / _hi columns); the `ci` column records which.
    Every group must hold exactly one row per seed (ValueError otherwise: the subset is too wide to average)."""
    stat_cols = [c for c in stat_cols if c in s.columns]
    rows = []
    for key, g in s.groupby(keys, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        seeds = [int(v) for v in g["seed"].to_numpy()]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"group {dict(zip(keys, key))} has {len(seeds)} rows for {len(set(seeds))} seed(s); "
                             "narrow the subset to one row per seed")
        n = len(seeds)
        row: dict[str, Any] = dict(zip(keys, key))
        row["n_seeds"] = n
        row["ci"] = f"t{round(ci_level * 100):d}_over_{n}_seed_means" if n >= 2 else f"block_bootstrap_within_seed{seeds[0]}"
        for st in stat_cols:
            m, lo, hi = t_interval(g[st].to_numpy(), ci_level)
            row[st] = m
            if st in boot_stats:
                if n < 2:
                    lo = float(g[f"{st}_lo"].iloc[0]) if f"{st}_lo" in g.columns else float("nan")
                    hi = float(g[f"{st}_hi"].iloc[0]) if f"{st}_hi" in g.columns else float("nan")
                row[f"{st}_lo"], row[f"{st}_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_order"] = df["arm"].map({a: i for i, a in enumerate(ARM_ORDER)}).fillna(len(ARM_ORDER))
    by = [c for c in ("level", "K", "_order", "window_offset", "seed") if c in df.columns]
    return df.sort_values(by).drop(columns="_order").reset_index(drop=True)


def headline_rows(summary: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows of `summary` inside the null-study headline subset."""
    if summary.empty:
        return summary.copy()
    hl = null_headline(cfg)
    m = summary.apply(lambda r: R.in_subset(R.spec_from_row(r), hl), axis=1).to_numpy(dtype=bool)
    return summary[m].copy()


def compact_summary(summary: pd.DataFrame, cfg: dict, ci_level: float | None = None) -> pd.DataFrame:
    """m6: the compact table as a frame. Headline subset; per (level, K, arm, W - K): n_seeds, means over
    seeds, t-intervals over seed means for BOOT_STATS (single seed: within-seed bounds), window W."""
    ci = float(cfg["metrics"]["bootstrap"]["ci_level"]) if ci_level is None else float(ci_level)
    s = headline_rows(summary, cfg)
    if s.empty:
        return pd.DataFrame(columns=COMPACT_KEYS + ["window", "n_seeds", "ci"])
    out = seed_summary(s, COMPACT_KEYS, COMPACT_STATS, ci)
    w = out["window_offset"].to_numpy(dtype=int)
    out.insert(4, "window", np.where(w > 0, out["K"].to_numpy(dtype=int) + w, 0))
    return _ordered(out)


def compact_by_seed(summary: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-seed rows of the headline subset with their within-seed block-bootstrap bounds."""
    s = headline_rows(summary, cfg)
    if s.empty:
        return s
    cols = COMPACT_KEYS + ["window", "seed"]
    for st in COMPACT_STATS:
        cols += [c for c in (st, f"{st}_lo", f"{st}_hi") if c in s.columns]
    return _ordered(s)[[c for c in cols if c in s.columns]]


def _fmt(df: pd.DataFrame) -> dict:
    return {c: "{:.4f}".format for c in df.columns if df[c].dtype.kind == "f" and c != "level"}


def compact_table(summary: pd.DataFrame, cfg: dict) -> str:
    """Text of the compact table (m6): means over seeds with the t-interval over seed means as *_lo / *_hi."""
    g = compact_summary(summary, cfg)
    if g.empty:
        return "(no rows)"
    show = ["level", "K", "arm", "window_offset", "window", "n_seeds", "mean_c", "mean_c_lo", "mean_c_hi", "p_cpos",
            "p_cneg", "width_diff", "width_diff_lo", "width_diff_hi", "gap_oracle", "gap_oracle_lo", "gap_oracle_hi",
            "exceedance", "exceedance_ref", "oracle_exceedance", "lemma_ii_max_ratio"]
    g = g[[c for c in show if c in g.columns]].rename(columns={
        "window_offset": "W-K", "window": "W", "width_diff": "dwidth_vs_none", "width_diff_lo": "dw_lo",
        "width_diff_hi": "dw_hi", "gap_oracle_lo": "gap_lo", "gap_oracle_hi": "gap_hi", "exceedance_ref": "exc_none",
        "oracle_exceedance": "exc_oracle", "lemma_ii_max_ratio": "lemma_ratio"})
    return g.to_string(index=False, formatters=_fmt(g))


def m0_reference(summary: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The Phase 0 review's M0 cell (delayed/gated, kappa = 2, tau = 0, hard dead-band) per (K, level, eta,
    W - K) over the whole grid: mean over seeds with the t-interval over seed means (single seed: within-seed
    bounds) for E[c], P(c > 0) and the width difference to delayed/none."""
    if summary.empty:
        return pd.DataFrame()
    s = summary[(summary["arm"] == "delayed/gated") & (summary["kappa"] == 2.0) & (summary["tau"] == 0.0)
                & (summary["deadband"].astype(str) == "hard")]
    if s.empty:
        return pd.DataFrame()
    ci = float(cfg["metrics"]["bootstrap"]["ci_level"])
    out = seed_summary(s, ["K", "level", "eta", "window_offset"], ["mean_c", "p_cpos", "width_diff"], ci)
    out.insert(4, "window", out["K"].to_numpy(dtype=int) + out["window_offset"].to_numpy(dtype=int))
    return out.sort_values(["K", "level", "eta", "window_offset"]).reset_index(drop=True)


# ------------------------------------------------------------------------------------- profiling
def profiling_summary(panel_log: list[dict], workers: int) -> dict[str, Any]:
    """m11: seconds per calibrator run and per panel (meta.json `profiling`)."""
    if not panel_log:
        return {"n_panels": 0, "workers": int(workers), "per_panel": []}
    runs = int(sum(int(p["n_runs"]) for p in panel_log))
    calib = float(sum(float(p["calibrator_seconds"]) for p in panel_log))
    return {"n_panels": len(panel_log), "workers": int(workers), "calibrator_runs": runs,
            "calibrator_seconds_total": calib, "calibrator_seconds_per_run_mean": calib / max(runs, 1),
            "calibrator_seconds_per_run_max": float(max(float(p["calibrator_seconds_max"]) for p in panel_log)),
            "panel_seconds_mean": float(np.mean([float(p["seconds"]) for p in panel_log])),
            "panel_seconds_max": float(max(float(p["seconds"]) for p in panel_log)),
            "oracle_seconds_mean": float(np.mean([float(p["oracle_seconds"]) for p in panel_log])),
            "per_panel": list(panel_log),
            "definition": "calibrator seconds = evf.sim_runner.RunResult.seconds (run_series + forecast_table) of "
                          "every grid configuration incl. the delayed/none references; panel seconds = build_panel "
                          "+ all runs + D9 statistics, wall clock inside the worker"}


def profiling_line(prof: dict) -> str:
    if not prof.get("n_panels"):
        return "profiling: no panels"
    return (f"profiling: {prof['calibrator_runs']} calibrator runs over {prof['n_panels']} panels on "
            f"{prof['workers']} worker(s): {prof['calibrator_seconds_per_run_mean']:.3f} s/run mean "
            f"({prof['calibrator_seconds_per_run_max']:.3f} max); {prof['panel_seconds_mean']:.1f} s/panel mean "
            f"({prof['panel_seconds_max']:.1f} max; oracle {prof['oracle_seconds_mean']:.1f} s/panel)")


# ---------------------------------------------------------------------------------------- figure
def fig_d9(summary: pd.DataFrame, cfg: dict, out: Path) -> bool:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    s = headline_rows(summary, cfg)
    if s.empty:
        return False
    s["order"] = s["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
    s["label"] = [f"{a} W=K+{w}" if w else a for a, w in zip(s["arm"], s["window_offset"])]
    s = s.sort_values(["order", "window_offset"])
    seed0 = int(s["seed"].min())
    Ks, levels = sorted(set(s["K"])), sorted(set(s["level"]))
    stats_ = [("mean_c", r"$\mathbb{E}[c]$ (log units)"), ("width_diff", "width minus delayed/none (log units)"),
              ("gap_oracle", r"mean $\log(u / u_{\rm oracle})$ (log units)")]
    n_rows = int(((s["K"] == Ks[0]) & (s["level"] == levels[0]) & (s["seed"] == seed0)).sum())
    fig, axes = plt.subplots(len(stats_), len(Ks) * len(levels), figsize=(6.75, max(2.3, 0.075 * n_rows) * len(stats_)),
                             squeeze=False, constrained_layout=True)
    col = 0
    for K in Ks:
        for lv in levels:
            d = s[(s["K"] == K) & (s["level"] == lv) & (s["seed"] == seed0)].reset_index(drop=True)
            y = np.arange(len(d))
            for ri, (stat, xlabel) in enumerate(stats_):
                ax = axes[ri][col]
                est, lo, hi = d[stat].to_numpy(), d[f"{stat}_lo"].to_numpy(), d[f"{stat}_hi"].to_numpy()
                ax.barh(y, est, color=OKABE_ITO[6 if stat != "gap_oracle" else 2], alpha=0.85, height=0.7)
                ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt="none", ecolor="k", elinewidth=0.7, capsize=2)
                ax.axvline(0, color="k", lw=0.8)
                ax.set_yticks(y)
                if col == 0:
                    ax.set_yticklabels(d["label"], fontsize=5.5)
                else:
                    ax.tick_params(labelleft=False)
                ax.invert_yaxis()
                ax.tick_params(axis="x", labelsize=6)
                if ri == 0:
                    ax.set_title(f"K = {K}, level {lv:.2f}", fontsize=8)
                ax.set_xlabel(xlabel, fontsize=6)
            col += 1
    fig.suptitle(f"D9 on the shift-free DGP with the oracle base (seed {seed0} only): within-seed block-bootstrap "
                 f"{int(cfg['metrics']['bootstrap']['ci_level'] * 100)}% CIs, shared blocks across methods", fontsize=8)
    fig.savefig(out / "d9_null.pdf", bbox_inches="tight")
    fig.savefig(out / "d9_null.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


# ------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "sim_study.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    cfg = R.load_study_config(args.config, quick=args.quick)
    cfg["seeds"] = [args.seed + i for i in range(int(cfg["n_seeds"]))]
    ns = cfg["null_study"]
    ci_level = float(cfg["metrics"]["bootstrap"]["ci_level"])
    run_dir = R.make_run_dir(args.out, "null_study", args.seed, args.quick)
    meta = R.base_meta(ROOT, run_dir, args.seed, cfg, sys.argv)
    grid = null_grid(cfg)
    grid_cfg = null_grid_cfg(cfg)
    jobs = [(R.PanelSpec(R.dgp_family(cfg, ns["dgp"]) if hasattr(R, "dgp_family") else ns["dgp"], seed, int(H),
                         float(lv), int(cfg["stride"])), cfg)
            for seed in cfg["seeds"] for H in ns["horizons"] for lv in cfg["levels"]]
    print(f"run_dir={run_dir}\nDGP={ns['dgp']} base={ns['base']} configs={len(grid)} "
          f"window_offset={grid_cfg['window_offset']} panels={len(jobs)}", flush=True)

    import os

    import pyarrow as pa
    import pyarrow.parquet as pq

    workers = args.workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    rows: list[dict] = []
    writer = None
    n_fc = 0
    panel_log: list[dict] = []

    def consume(res: dict) -> None:
        nonlocal writer, n_fc
        rows.extend(res["rows"])
        for fr in res["frames"]:
            tbl = pa.Table.from_pandas(fr, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(run_dir / "forecasts.parquet", tbl.schema, compression="zstd")
            writer.write_table(tbl)
            n_fc += len(fr)
        sp = res["spec"]
        n_runs = int(res["n_runs"])
        panel_log.append({"seed": sp.seed, "horizon": sp.horizon, "level": sp.level, "seconds": res["seconds"],
                          "oracle_seconds": res["oracle_seconds"], "n_eval": res["n_eval"], "n_runs": n_runs,
                          "calibrator_seconds": res["calibrator_seconds"],
                          "calibrator_seconds_per_run": res["calibrator_seconds"] / max(n_runs, 1),
                          "calibrator_seconds_max": res["calibrator_seconds_max"],
                          **{f"sec_{k}": v for k, v in res["panel_seconds"].items()}})
        print(f"  panel seed={sp.seed} H={sp.horizon:3d} level={sp.level:.2f}: {res['seconds']:6.1f}s "
              f"n_eval={res['n_eval']} oracle={res['oracle_seconds']:.1f}s "
              f"calibrator={panel_log[-1]['calibrator_seconds_per_run']:.3f}s/run x {n_runs}", flush=True)

    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            consume(run_panel(job))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
            for res in ex.map(run_panel, jobs):
                consume(res)
    if writer is not None:
        writer.close()
    summary = pd.DataFrame(rows)
    summary.to_csv(run_dir / "null_summary.csv", index=False)
    pd.DataFrame(panel_log).to_csv(run_dir / "panels.csv", index=False)
    compact = compact_summary(summary, cfg) if len(summary) else pd.DataFrame()
    compact.to_csv(run_dir / "null_compact.csv", index=False)
    by_seed = compact_by_seed(summary, cfg) if len(summary) else pd.DataFrame()
    by_seed.to_csv(run_dir / "null_compact_by_seed.csv", index=False)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig_ok = fig_d9(summary, cfg, fig_dir) if len(summary) else False

    n_fail = int((~summary["lemma_ok"]).sum()) if len(summary) else 0
    n_seeds = int(summary["seed"].nunique()) if len(summary) else 0
    prof = profiling_summary(panel_log, workers)
    meta.update({"n_calibrator_configs": len(grid), "n_panels": len(jobs), "n_cells": len(summary),
                 "n_forecast_rows": n_fc, "lemma_failures": n_fail, "figure": fig_ok, "workers": workers,
                 "n_seeds": n_seeds, "null_grid": {"window_offset": grid_cfg["window_offset"], "n_configs": len(grid),
                                                  "headline": null_headline(cfg)},
                 "compact_ci": ("t-interval over seed means" if n_seeds >= 2 else "within-seed block bootstrap (single seed)"),
                 "profiling": prof, "elapsed_seconds": time.perf_counter() - t_start})
    R.write_meta(run_dir, meta)
    ci_txt = (f"{round(ci_level * 100)}% t-interval over the {n_seeds} seed means" if n_seeds >= 2
              else f"within-seed {round(ci_level * 100)}% block-bootstrap CI (single seed)")
    header = (f"=== D9 (primary H3 statistic): headline subset of the null grid (window offsets "
              f"{grid_cfg['window_offset']}); mean over {n_seeds} seed(s); *_lo / *_hi = {ci_txt}; per-seed rows with "
              "their block-bootstrap bounds in null_compact_by_seed.csv ===")
    lines = [header, compact_table(summary, cfg) if len(summary) else "(no rows)"]
    m0 = m0_reference(summary, cfg)
    if len(m0):
        m0_header = ("M0 reference (phase0_review): E[c] ~ +0.05 for gated at kappa = 2, W = 24 and K = 5 (fixed W). "
                     "Here W = K + offset (offset 19 -> W = 24 at K = 5); delayed/gated, kappa = 2, tau = 0, hard; "
                     f"mean over seeds, *_lo / *_hi = {ci_txt}:")
        lines += ["", m0_header, m0.drop(columns="ci").to_string(index=False, formatters=_fmt(m0))]
    lines += ["", profiling_line(prof), "", f"Lemma 1 failures: {n_fail} / {len(summary)} runs"]
    text = "\n".join(lines)
    file_text = text
    if n_seeds >= 2 and len(by_seed):
        file_text += "\n\n=== per-seed rows (within-seed block-bootstrap bounds) ===\n" + \
                     by_seed.to_string(index=False, formatters=_fmt(by_seed))
    (run_dir / "summary.txt").write_text(file_text + "\n")
    print("\n" + text)
    print(f"wrote {run_dir} ({len(summary)} cells, {n_fc} forecast rows, {meta['elapsed_seconds']:.0f}s)")
    assert n_fail == 0, "Lemma 1 violated (see null_summary.csv)"
    return 0


if __name__ == "__main__":
    sys.exit(main())
