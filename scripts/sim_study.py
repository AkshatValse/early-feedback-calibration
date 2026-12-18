#!/usr/bin/env python
"""Phase 2 simulation study (docs/phase_plan.md task 2.6; docs/research_plan.md Phase 2).

Grid: DGP entry x base x calibrator configuration x K in {0, 5, 23} (H = 12 / 72 / 288 at stride 12) x
level x seed, every cell run through evf.calibration.run_series (finalize_tail=True) via evf.sim_runner. The
calibrator grid is the study grid plus the bake-off's budget-matching eta grid of the 'none' families
(evf.sim_runner.bakeoff_grid; the selection itself is scripts/select_rule.py).

Outputs under --out/<run_id>/:
  forecasts.parquet      per-forecast rows with the cell keys (all cells in --quick; the `headline` subset of
                         configs/sim_study.yaml in a full run, see `store_forecasts`)
  summary.csv            one row per cell: exceedance, |exc - alpha|, GPL quantile score, mean log width, D1,
                         D3, D4, D5 (window arms, shared block bootstrap over origins), D6 against the
                         clairvoyant AND the persistence oracle, D8, lead-time quantiles, the H1 block (below)
                         for every event set, time-to-recover, Lemma 1 check, per-cell timings
  feasibility.csv        D2 for every (horizon, level, W, tau) of the grid
  h2_matched_width.csv   H2: mean log width interpolated at exceedance = alpha along the eta sweep of every
                         arm / window configuration, with the delayed/none reference
  figures/*.pdf          shift timeline, excess-miss bars, width-coverage frontier, calm coverage, lead times
  panels.csv, meta.json  per-panel timings and provenance (config, seed(s), git SHA, versions, profiling line,
                         gate-check outcome)

Event sets (methods review M1). H1 statistics are computed for three sets of up events per panel: `dgp`
(the scheduled start bars of the DGP calendar, a diagnostic) and `expost_k<k>` for k in `power.k_mult`
(the protocol's ex-post detector evf.metrics.shift_events: trailing 24h RV > k x the trailing 30-day median,
successive events >= L origins apart). Columns carry the suffix `_dgp` / `_expost_k2` / `_expost_k3`; the
unsuffixed H1 columns (n_up_events, excess_*, recover_*, d8_*, d4_post_up_*) copy the primary set
`bakeoff.event_set` (default expost_k2), which also drives the figure; `h1_event_set` names it. The regime
segments of D4 (all, calm) and its post_down window stay DGP-based.

H1 CI (review B1): the EVENT is the resampling unit. excess_diff_vs_none is the mean over complete up events
of (excess misses of the arm - excess misses of delayed/none at the same eta) in the L origins after the
event; the CI is the percentile interval of that mean over `n_boot` resamples of the events, drawn once per
panel and event set and shared by every base x configuration; it is NaN when fewer than MIN_EVENTS_FOR_CI
events are available. The stationary block bootstrap over origins is used for origin-level statistics only
(D5 here, D9 in null_study).

Which contrast isolates early information. excess_diff_vs_none contrasts an arm with delayed/none, so it mixes
the window rule with the early-feedback channels (delayed/resolved, which uses no early information at all,
already shows most of the gain). excess_diff_vs_off (+ `_off_lo/_off_hi`, same event resamples) contrasts the
arm with its neither-channel twin when_known/X[off] (sim_runner docstring, 2 x 2 decomposition): that is the
effect of early confirmations given the window rule X. It is NaN for arms without a twin in the grid
(delayed/resolved, delayed/naive) and for the twins themselves.

Ex-post detector quality. The protocol's detector also fires on shift-free paths, so panels.csv and summary.txt
report, per ex-post set, how many of its up events fall inside a scheduled burst (precision), how many scheduled
bursts it finds (recall) and the median detection lag in hours.

Gate checks (printed, recorded in meta.json, then asserted so the outputs survive for inspection): every
integrator run satisfies Lemma 1 (i)-(ii) with B and C computed post hoc; at K = 0 the use_early on/off twins
and the delayed/X vs when_known/X pairs issue identical bounds (nothing is pending at an issue); at every K
when_known/none[off] equals delayed/none bit for bit (sanity twin); the bake-off budget is equal per family.

Usage:
    .venv/bin/python scripts/sim_study.py --config configs/sim_study.yaml --seed 0 --out results [--quick]
                                          [--workers N]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evf.metrics as M
import evf.sim_runner as R
from evf.sim import simulate_path

FC_COLUMNS = ["family", "regime_family", "base", "horizon", "K", "level", "seed", "arm", "integrator", "correction",
              "use_early", "eta", "window_offset", "window", "kappa", "tau", "deadband", "cmax", "idx", "issue_bar",
              "end_bar", "base_log_upper", "theta", "correction_c", "log_upper", "oracle_log_upper",
              "oracle_persist_log_upper", "y", "err", "void", "y_known", "tail", "detect_bar", "partial", "miss_known",
              "regime", "in_eval"]
SEGMENTS = ("all", "calm", "post_up", "post_down")
ARM_ORDER = ["delayed/none", "when_known/none", "when_known/none[off]", "delayed/resolved", "delayed/naive",
             "delayed/gated", "when_known/gated", "when_known/gated[off]", "delayed/gated_resolved",
             "when_known/gated_resolved", "when_known/gated_resolved[off]", "delayed/expected",
             "when_known/expected", "when_known/expected[off]"]
# Okabe-Ito (colourblind-safe), assigned to arms in fixed order; line styles distinguish the rest.
OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
ARM_STYLE = {
    "delayed/none": (OKABE_ITO[0], "-", "o"), "when_known/none": (OKABE_ITO[5], "--", "s"),
    "when_known/none[off]": (OKABE_ITO[5], ":", "s"), "delayed/resolved": (OKABE_ITO[7], "-.", "v"),
    "delayed/naive": (OKABE_ITO[4], "-", "^"), "delayed/gated": (OKABE_ITO[1], "--", "D"),
    "when_known/gated": (OKABE_ITO[6], "-", "D"), "when_known/gated[off]": (OKABE_ITO[6], ":", "D"),
    "delayed/gated_resolved": (OKABE_ITO[2], "--", "P"), "when_known/gated_resolved": (OKABE_ITO[2], "-", "P"),
    "when_known/gated_resolved[off]": (OKABE_ITO[2], ":", "P"), "delayed/expected": (OKABE_ITO[3], "--", "X"),
    "when_known/expected": (OKABE_ITO[3], "-", "X"), "when_known/expected[off]": (OKABE_ITO[3], ":", "X"),
}
BARS_PER_HOUR = 12
EVENT_TAG_DGP = "dgp"                 # DGP-truth event set (diagnostic)
DEFAULT_PRIMARY_EVENTS = "expost_k2"  # primary H1 event set unless bakeoff.event_set says otherwise
DEFAULT_K_MULT = (2.0, 3.0)           # protocol detector thresholds when power.k_mult is absent
DEFAULT_MEDIAN_DAYS = 30
MIN_EVENTS_FOR_CI = 5                 # the event-level bootstrap CI is suppressed below this many events
H1_COLUMNS = ("n_up_events", "excess_mean", "excess_total", "excess_ref_mean", "excess_diff_vs_none",
              "excess_diff_lo", "excess_diff_hi", "excess_off_mean", "excess_diff_vs_off", "excess_diff_off_lo",
              "excess_diff_off_hi", "recover_median", "recover_frac", "recover_median_2s",
              "recover_frac_2s", "d8_n_events", "d8_excess_total", "d8_excess_prevented", "d8_n_prevented",
              "d8_n_caused")
# rng sub-streams of this script (evf.sim uses 1-3, sim_runner 7, null_study 5)
STREAM_EVAL_BOOT, STREAM_EVENT_BOOT = 8, 9


# ====================================================================== event sets and bootstraps
def expost_tag(k: float) -> str:
    return f"expost_k{float(k):g}"


def _dgp_code(name: str) -> int:
    """Stable small integer for a DGP entry name (seeds the per-panel bootstrap streams)."""
    return zlib.crc32(name.encode()) % 100_000


def separate_same_kind(ev: pd.DataFrame, min_sep: int) -> tuple[pd.DataFrame, int]:
    """Drop events closer than `min_sep` bars to the previous kept event of the same kind (review m2: the
    post-event windows of excess_misses_after must not overlap). Returns (events, n_dropped)."""
    if len(ev) == 0:
        return ev.reset_index(drop=True), 0
    e = ev.sort_values("bar", kind="stable").reset_index(drop=True)
    keep, last = [], {}
    for bar, kind in zip(e["bar"].to_numpy(), e["kind"].to_numpy()):
        ok = bar - last.get(kind, -np.inf) >= min_sep
        keep.append(bool(ok))
        if ok:
            last[kind] = bar
    out = e[np.asarray(keep, dtype=bool)].reset_index(drop=True)
    return out, int(len(e) - len(out))


def panel_event_sets(panel: R.Panel, cfg: dict, L: int, stride: int) -> tuple[dict[str, pd.DataFrame], int]:
    """The event sets of a panel (columns bar, kind): DGP truth (same-kind events >= L origins apart) and the
    protocol's ex-post detector at every k of `power.k_mult`. Returns (sets, n_dgp_events_dropped)."""
    pw = cfg.get("power", {}) or {}
    ks = [float(k) for k in pw.get("k_mult", DEFAULT_K_MULT)]
    median_days = int(pw.get("median_days", DEFAULT_MEDIAN_DAYS))
    dgp, n_dropped = separate_same_kind(panel.events, L * stride)
    sets = {EVENT_TAG_DGP: dgp}
    for k in ks:
        ev = M.shift_events(panel.x, int(panel.cfg.bars_per_day), k, median_days=median_days, min_separation=L * stride)
        sets[expost_tag(k)] = ev[["bar", "kind"]].reset_index(drop=True)
    return sets, n_dropped


def event_set_diagnostics(raw_events: pd.DataFrame, sets: dict[str, pd.DataFrame],
                          tail_bars: int = 288) -> dict[str, dict[str, float]]:
    """How the ex-post event sets relate to the DGP's scheduled up events (review M1). A scheduled up / jump /
    spike event owns the window [start_bar, end_bar + tail_bars] (the tail allows for the trailing-24h RV that
    stays elevated after a burst ends). Per ex-post tag: n_up (all ex-post up events), n_in_burst (those inside
    some window; the rest are triggers with no scheduled shift behind them), n_bursts / n_bursts_detected
    (scheduled events whose window holds at least one ex-post up event: recall) and the median detection lag in
    hours, first ex-post up event in the window minus the scheduled start (NaN if nothing was detected)."""
    up = raw_events[raw_events["type"].isin(["up", "jump", "spike"])] if len(raw_events) else raw_events
    starts = up["start_bar"].to_numpy(dtype=np.int64) if len(up) else np.zeros(0, dtype=np.int64)
    ends = up["end_bar"].to_numpy(dtype=np.int64) if len(up) else np.zeros(0, dtype=np.int64)
    out: dict[str, dict[str, float]] = {}
    for tag, ev in sets.items():
        if tag == EVENT_TAG_DGP:
            continue
        bars = ev.loc[ev["kind"] == "up", "bar"].to_numpy(dtype=np.int64)
        in_any = np.zeros(bars.shape[0], dtype=bool)
        lags = []
        for st, en in zip(starts, ends):
            inside = (bars >= st) & (bars <= en + tail_bars)
            in_any |= inside
            if inside.any():
                lags.append((bars[inside].min() - st) / BARS_PER_HOUR)
        out[tag] = {"n_up": int(bars.size), "n_in_burst": int(in_any.sum()), "n_bursts": int(starts.size),
                    "n_bursts_detected": len(lags), "median_lag_hours": float(np.median(lags)) if lags else float("nan")}
    return out


def event_diag_table(panels: pd.DataFrame) -> str:
    """Per DGP entry x ex-post set: pooled precision (share of ex-post up events inside a scheduled burst),
    recall (scheduled bursts with a detection) and the median lag, from the panel log (one row per DGP x seed;
    horizons and levels share the path)."""
    tags = sorted({c[len("n_up_in_burst_"):] for c in panels.columns if c.startswith("n_up_in_burst_")})
    if panels.empty or not tags:
        return "(no ex-post event sets)"
    d = panels.drop_duplicates(["family", "seed"])
    rows = []
    for fam, g in d.groupby("family", sort=False):
        for tag in tags:
            n_up, n_in = int(g[f"n_up_all_{tag}"].sum()), int(g[f"n_up_in_burst_{tag}"].sum())
            nb, nd = int(g["n_dgp_bursts"].sum()), int(g[f"n_bursts_detected_{tag}"].sum())
            rows.append({"dgp": fam, "event_set": tag, "seeds": len(g), "ex-post up events": n_up,
                         "per seed": n_up / max(len(g), 1), "in a scheduled burst": n_in,
                         "precision": n_in / n_up if n_up else np.nan, "scheduled bursts": nb,
                         "detected": nd, "recall": nd / nb if nb else np.nan,
                         "median lag (h)": float(g[f"lag_median_h_{tag}"].median())})
    t = pd.DataFrame(rows)
    return t.to_string(index=False, float_format=lambda v: f"{v:.2f}")


# ============================================================================ per-cell summary
def _seg_value(df: pd.DataFrame, seg: str, col: str) -> float:
    return float(df.loc[seg, col]) if seg in df.index and col in df.columns else float("nan")


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame({"bar": pd.Series(dtype=np.int64), "kind": pd.Series(dtype=object)})


def _paired_excess(ex: pd.DataFrame, ref_ex: pd.DataFrame, idx_ev: np.ndarray | None,
                   ci_level: float) -> tuple[float, float, float, float]:
    """(reference mean excess, mean per-event difference ex - ref, CI lo, CI hi) over the same complete events.
    All NaN when the two runs do not share the event set; the CI is NaN unless `idx_ev` matches the event
    count and there are at least MIN_EVENTS_FOR_CI events (evf.metrics.event_bootstrap_ci)."""
    nan = float("nan")
    if not np.array_equal(ex["event"].to_numpy(), ref_ex["event"].to_numpy()):
        return nan, nan, nan, nan
    d = ex["excess"].to_numpy(dtype=float) - ref_ex["excess"].to_numpy(dtype=float)
    lo = hi = nan
    if idx_ev is not None and idx_ev.shape[1] == len(d):
        _, lo, hi = M.event_bootstrap_ci(d, idx_ev, ci_level, min_events=MIN_EVENTS_FOR_CI)
    return float(ref_ex["excess"].mean()), float(d.mean()), lo, hi


def h1_block(fe: pd.DataFrame, ref_none: pd.DataFrame | None, ev: pd.DataFrame, L: int, alpha: float, W8: int,
             idx_ev: np.ndarray | None, ci_level: float, rc: dict, ref_off: pd.DataFrame | None = None) -> dict[str, Any]:
    """The H1 statistics of one cell for one event set: excess misses after the complete up events, the
    event-level paired difference vs delayed/none with its bootstrap CI (review B1), the same contrast against
    the arm's `neither channel` twin when_known/X[off] (`ref_off`: the effect of early information, review M4),
    D8 and time-to-recover (one-sided by default, review M5; the two-sided variant as *_2s). Keys are those of
    H1_COLUMNS."""
    up = ev[ev["kind"] == "up"].reset_index(drop=True)
    out: dict[str, Any] = {k: np.nan for k in H1_COLUMNS}
    out.update({"n_up_events": 0, "d8_n_events": 0, "d8_n_prevented": 0, "d8_n_caused": 0})
    ex = M.excess_misses_after(fe, up, L, alpha) if len(up) else pd.DataFrame()
    n = len(ex)
    out["n_up_events"] = n
    if n:
        out["excess_mean"], out["excess_total"] = float(ex["excess"].mean()), float(ex["excess"].sum())
        if ref_none is not None:
            exr = M.excess_misses_after(ref_none, up, L, alpha)
            (out["excess_ref_mean"], out["excess_diff_vs_none"], out["excess_diff_lo"],
             out["excess_diff_hi"]) = _paired_excess(ex, exr, idx_ev, ci_level)
        if ref_off is not None:
            exo = M.excess_misses_after(ref_off, up, L, alpha)
            (out["excess_off_mean"], out["excess_diff_vs_off"], out["excess_diff_off_lo"],
             out["excess_diff_off_hi"]) = _paired_excess(ex, exo, idx_ev, ci_level)
    if ref_none is not None and len(up):
        d8 = M.d8_excess_width_hours(fe, ref_none, up, W8)
        d8 = d8[d8["complete"]]
        out.update({"d8_n_events": len(d8), "d8_excess_total": float(d8["excess_total"].sum()),
                    "d8_excess_prevented": float(d8["excess_prevented"].sum()),
                    "d8_n_prevented": int(d8["n_prevented"].sum()), "d8_n_caused": int(d8["n_caused"].sum())})
    if len(up):
        two_sided = bool(rc.get("two_sided", False))
        for suffix, ts in (("", two_sided), ("_2s", True)):
            tr = M.time_to_recover(fe, up, alpha, float(rc["tol"]), int(rc["window"]), two_sided=ts,
                                   max_origins=int(rc["max_origins"]))
            rec = tr["origins_to_recover"]
            out[f"recover_median{suffix}"] = float(rec.median()) if rec.notna().any() else np.nan
            out[f"recover_frac{suffix}"] = float(rec.notna().mean()) if len(tr) else np.nan
    return out


def summarize_cell(fc: pd.DataFrame, panel: R.Panel, spec: R.CalibratorSpec, ref_none: pd.DataFrame | None,
                   ref_resolved: pd.DataFrame | None, mcfg: dict, shared: dict, theta_final: float,
                   seconds: float, ref_off: pd.DataFrame | None = None) -> dict[str, Any]:
    """All per-cell scalars of summary.csv (metrics on the evaluation rows; Lemma 1 on every row).

    `shared` holds what every cell of the panel shares: `event_sets` (tag -> events), `idx_ev` (tag -> event
    resamples or None), `idx_eval` (block-bootstrap rows over the D5-eligible origins or None), `ci_level`
    and `primary` (the H1 event set copied to the unsuffixed columns). `ref_off` is the evaluation-period table of
    the arm's neither-channel twin when_known/X[off] (None for arms without one, and for the twin itself).
    """
    t_cell = time.perf_counter()
    alpha, L = panel.alpha, int(mcfg["L"])
    ci_level = float(shared.get("ci_level", mcfg["bootstrap"]["ci_level"]))
    fe = fc[fc["in_eval"]].reset_index(drop=True)
    first_bar = int(fe["issue_bar"].iloc[0]) if len(fe) else 0
    sets = {tag: ev[ev["bar"] >= first_bar].reset_index(drop=True) for tag, ev in shared["event_sets"].items()}
    ev_dgp = sets.get(EVENT_TAG_DGP, _empty_events())
    primary = shared.get("primary", DEFAULT_PRIMARY_EVENTS)
    if primary not in sets:
        primary = next(iter(sets))
    row: dict[str, Any] = {}
    row.update(M.headline(fe, alpha, cmax=spec.cmax))
    row.pop("alpha", None)
    # D1 sign / magnitude of c
    d1 = M.d1_c_profile(fe, spec.cmax)
    for seg in ("all", "calm"):
        for col in ("p_pos", "p_neg", "p_zero", "p_cap", "mean_c"):
            row[f"d1_{seg}_{col}"] = _seg_value(d1, seg, col)
    # D3 theta by regime vs delayed/resolved at the same W (delayed/none for arms without a window)
    d3 = M.d3_theta_by_regime(fe, ref_resolved)
    for seg in ("all", "calm", "post_up", "post_down"):
        row[f"d3_{seg}_theta"] = _seg_value(d3, seg, "theta_mean")
        row[f"d3_{seg}_theta_diff"] = _seg_value(d3, seg, "theta_diff")
    # D4 conditional coverage and width with delayed/none as the reference. Regime segments (all, calm) and the
    # post_down window come from the DGP; the post_up window is reported for EVERY event set with the suffixes
    # _dgp / _expost_k<k> (review M1) and the unsuffixed d4_post_up_* copy the primary set, like the H1 columns.
    d4 = M.d4_conditional(fe, L, ev_dgp, ref_none)
    for seg in SEGMENTS:
        row[f"d4_{seg}_n"] = int(d4.loc[seg, "n"]) if seg in d4.index else 0
        row[f"d4_{seg}_exc"] = _seg_value(d4, seg, "exceedance")
        row[f"d4_{seg}_width"] = _seg_value(d4, seg, "mean_log_width")
        row[f"d4_{seg}_exc_ref"] = _seg_value(d4, seg, "exceedance_ref")
        row[f"d4_{seg}_width_excess"] = _seg_value(d4, seg, "width_excess")
    for tag, ev in sets.items():
        d4t = d4 if tag == EVENT_TAG_DGP else M.d4_conditional(fe, L, ev, ref_none)
        row[f"d4_post_up_n_{tag}"] = int(d4t.loc["post_up", "n"]) if "post_up" in d4t.index else 0
        for col, name in (("exceedance", "exc"), ("mean_log_width", "width"), ("exceedance_ref", "exc_ref"),
                          ("width_excess", "width_excess")):
            row[f"d4_post_up_{name}_{tag}"] = _seg_value(d4t, "post_up", col)
        if tag == primary:
            row["d4_post_up_n"] = row[f"d4_post_up_n_{tag}"]
            for name in ("exc", "width", "exc_ref", "width_excess"):
                row[f"d4_post_up_{name}"] = row[f"d4_post_up_{name}_{tag}"]
    # D6 oracle gap: clairvoyant oracle and (review m5) the persistence oracle
    d6 = M.d6_oracle_gap(fe)
    for seg in SEGMENTS:
        row[f"d6_{seg}_gap"] = _seg_value(d6, seg, "mean_gap")
    row["d6_all_oracle_exc"] = _seg_value(d6, "all", "oracle_exceedance")
    if "oracle_persist_log_upper" in fe.columns:
        d6p = M.d6_oracle_gap(fe.assign(oracle_log_upper=fe["oracle_persist_log_upper"]))
        for seg in SEGMENTS:
            row[f"d6_{seg}_gap_persist"] = _seg_value(d6p, seg, "mean_gap")
        row["d6_all_oracle_exc_persist"] = _seg_value(d6p, "all", "oracle_exceedance")
    # D5 paired conditional miss rate (window arms; shared block bootstrap over the eligible origins, review M2)
    row.update({"d5_diff": np.nan, "d5_diff_lo": np.nan, "d5_diff_hi": np.nan, "d5_cf_diff": np.nan,
                "d5_cf_diff_lo": np.nan, "d5_cf_diff_hi": np.nan, "d5_n_pos": 0, "d5_n_zero": 0, "d5_n_eligible": 0,
                "d5_ci_shared": False})
    t_d5 = time.perf_counter()
    if spec.has_window and len(fe) > L + 1:
        idx = shared.get("idx_eval")
        try:
            d5 = M.d5_paired_conditional_miss(fe, L, idx=idx, ci_level=ci_level) if idx is not None else \
                M.d5_paired_conditional_miss(fe, L, n_boot=0)
            ci_shared = idx is not None
        except ValueError:                      # eligible-row count differs from the shared index (voids)
            d5 = M.d5_paired_conditional_miss(fe, L, n_boot=0)
            ci_shared = False
        row.update({f"d5_{k}": float(d5[k]) for k in ("diff", "diff_lo", "diff_hi", "cf_diff", "cf_diff_lo", "cf_diff_hi")})
        row.update({"d5_n_pos": int(d5["n_pos"]), "d5_n_zero": int(d5["n_zero"]), "d5_n_eligible": int(d5["n_eligible"]),
                    "d5_ci_shared": bool(ci_shared)})
    row["seconds_d5"] = time.perf_counter() - t_d5
    # lead times (bars remaining at detection)
    lt = M.lead_times(fe).astype(float)
    qs = np.percentile(lt, [10, 50, 90]) if lt.size else (np.nan, np.nan, np.nan)
    row.update({"lead_bars_q10": float(qs[0]), "lead_bars_q50": float(qs[1]), "lead_bars_q90": float(qs[2])})
    # H1 block per event set; the primary set is copied to the unsuffixed columns
    W8 = spec.window(panel.K) if spec.has_window else int(mcfg["d8_window_none"])
    blocks = {tag: h1_block(fe, ref_none, ev, L, alpha, W8, (shared.get("idx_ev") or {}).get(tag), ci_level,
                            mcfg["recover"], ref_off=ref_off)
              for tag, ev in sets.items()}
    for tag, blk in blocks.items():
        row.update({f"{k}_{tag}": v for k, v in blk.items()})
    row.update(blocks[primary])
    row["h1_event_set"] = primary
    # Lemma 1 gate on every forecast of the run
    row.update(R.lemma1_check(fc, alpha, spec.eta, panel.K, theta_final))
    row["theta_final"] = theta_final
    row["seconds"] = seconds
    row["seconds_metrics"] = time.perf_counter() - t_cell
    return row


def fc_rows(fc: pd.DataFrame, keys: dict) -> pd.DataFrame:
    """Per-forecast rows with the cell keys in the fixed parquet column order."""
    out = fc.rename(columns={"correction": "correction_c"}).copy()
    for k, v in keys.items():
        if k in ("stride", "alpha"):
            continue
        out[k] = v
    for col in FC_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out = out[FC_COLUMNS]
    for col in ("family", "regime_family", "base", "arm", "integrator", "correction", "deadband", "regime"):
        out[col] = out[col].astype(str)
    return out


# ================================================================================= one panel
def _twin(s: R.CalibratorSpec, **changes) -> R.CalibratorSpec:
    return R.CalibratorSpec(**{**s.__dict__, **changes})


def run_panel(job: tuple[R.PanelSpec, dict]) -> dict:
    """Worker: build one panel and run every base x calibrator configuration on it."""
    spec, cfg = job
    t0 = time.perf_counter()
    mcfg = cfg["metrics"]
    bp = cfg["base_params"]
    L, stride = int(mcfg["L"]), int(spec.stride)
    panel = R.build_panel(spec, int(cfg["n_days"]), R.sim_cfg_for(cfg, spec.dgp), R.regime_cfg_for(cfg, spec.dgp),
                          bases=list(cfg["bases"]), base_cfg=bp, fit_days=float(cfg["origins"]["fit_days"]),
                          burnin_days=float(cfg["origins"]["burnin_days"]), n_mc=int(bp["oracle"]["n_mc"]),
                          clairvoyant=bool(bp["oracle"].get("clairvoyant", True)), persistence_oracle=True)
    specs = R.calibrator_grid(R.bakeoff_grid(cfg))
    store = cfg.get("store_forecasts", "headline")
    headline = cfg.get("headline", {})
    boot = mcfg["bootstrap"]
    n_boot, ci_level = int(boot["n_boot"]), float(boot["ci_level"])
    panel_code = [spec.seed, spec.horizon, round(spec.level * 1000), _dgp_code(spec.dgp)]
    # ---- shared across every base x configuration of the panel: event sets, event resamples, D5 block rows
    event_sets, n_ev_dropped = panel_event_sets(panel, cfg, L, stride)
    event_diag = event_set_diagnostics(panel.path["events"], event_sets)
    probe = pd.DataFrame({"issue_bar": panel.origins[panel.eval_mask], "void": False, "y": 1.0, "y_known": True})
    probe["end_bar"] = probe["issue_bar"] + spec.horizon
    for col in ("base_log_upper", "theta", "correction", "log_upper", "err"):
        probe[col] = 0.0
    first_eval = int(probe["issue_bar"].iloc[0]) if len(probe) else 0
    rng_ev = np.random.default_rng([STREAM_EVENT_BOOT, *panel_code])
    idx_ev: dict[str, np.ndarray | None] = {}
    n_complete: dict[str, int] = {}
    for tag, ev in event_sets.items():
        up = ev[(ev["kind"] == "up") & (ev["bar"] >= first_eval)]
        n = len(M.excess_misses_after(probe, up, L, 0.0)) if len(up) and len(probe) else 0
        n_complete[tag] = n
        idx_ev[tag] = M.event_bootstrap_indices(n, n_boot, rng_ev) if n >= MIN_EVENTS_FOR_CI else None
    n_eval = len(probe)
    idx_eval = None
    if n_eval - L >= 2:
        n_elig = int(M.d5_paired_conditional_miss(probe, L, n_boot=0)["n_eligible"])
        assert n_elig == n_eval - L, f"D5 eligible rows {n_elig} != n_eval - L = {n_eval - L}"
        rng_eval = np.random.default_rng([STREAM_EVAL_BOOT, *panel_code])
        idx_eval = M.stationary_block_bootstrap_indices(n_elig, min(int(boot["block"]), n_elig), n_boot, rng_eval)
    primary = str((cfg.get("bakeoff") or {}).get("event_set", DEFAULT_PRIMARY_EVENTS))
    shared = {"event_sets": event_sets, "idx_ev": idx_ev, "idx_eval": idx_eval, "ci_level": ci_level, "primary": primary}

    summary: list[dict] = []
    frames: list[pd.DataFrame] = []
    twin_counts = {"k0_onoff": 0, "k0_integrator": 0, "none_off": 0}
    twin_failures: dict[str, list[str]] = {"k0_onoff": [], "k0_integrator": [], "none_off": []}
    prof = {"n_runs": 0, "calib_seconds": 0.0, "metrics_seconds": 0.0, "d5_seconds": 0.0}

    def run(s: R.CalibratorSpec, b: np.ndarray, cache: dict) -> R.RunResult:
        if s not in cache:
            cache[s] = R.run_calibrator(panel.x, panel.origins, b, s, panel.alpha, spec.horizon, spec.stride,
                                        panel.regime, panel.oracle_log_upper, panel.eval_mask,
                                        oracle_persist_log_upper=panel.oracle_persist_log_upper)
            prof["n_runs"] += 1
            prof["calib_seconds"] += cache[s].seconds
        return cache[s]

    off_of = {s: _twin(s, integrator="when_known", use_early=False) for s in specs}
    spec_set = set(specs)
    needs_off = {off_of[s] for s in specs if off_of[s] != s and off_of[s] in spec_set}
    # the neither-channel twins run first so that every on-spec can be paired with its twin; the rows are
    # restored to grid order afterwards
    order = sorted(range(len(specs)), key=lambda i: (specs[i].use_early, i))
    for base in cfg["bases"]:
        b = panel.bases[base]
        cache: dict[R.CalibratorSpec, R.RunResult] = {}
        refs = {s.reference() for s in specs} | {s.resolved_reference() for s in specs}
        for s in refs:
            run(s, b, cache)
        off_eval: dict[R.CalibratorSpec, pd.DataFrame] = {}      # slim evaluation-period tables of the twins
        bounds: dict[R.CalibratorSpec, np.ndarray] = {}
        base_rows: list[tuple[int, dict]] = []
        for i in order:
            s = specs[i]
            r = run(s, b, cache)
            keys = R.cell_keys(panel, base, s)
            rn = cache[s.reference()].fc
            rr = cache[s.resolved_reference()].fc
            ev_mask = panel.eval_mask
            ro = off_of[s]
            ref_off = off_eval.get(ro) if (ro != s and ro in spec_set) else None
            row = dict(keys)
            row.update(summarize_cell(r.fc, panel, s, rn[ev_mask].reset_index(drop=True),
                                      rr[ev_mask].reset_index(drop=True), mcfg, shared, r.theta_final, r.seconds,
                                      ref_off=ref_off))
            prof["metrics_seconds"] += row["seconds_metrics"]
            prof["d5_seconds"] += row["seconds_d5"]
            base_rows.append((i, row))
            if s in needs_off:
                off_eval[s] = r.fc[ev_mask][list(M.REQUIRED_COLUMNS)].reset_index(drop=True)
            if store == "all" or (store == "headline" and R.in_subset(s, headline)):
                frames.append(fc_rows(r.fc, keys))
            bounds[s] = r.fc["log_upper"].to_numpy()
            if s not in refs:
                del cache[s]
        summary.extend(row for _, row in sorted(base_rows, key=lambda t: t[0]))
        # ---- negative-control identities (review M4 / m17): see the sim_runner module docstring
        for s in specs:
            if s.integrator == "when_known" and s.use_early and panel.K == 0:
                for name, t in (("k0_onoff", _twin(s, use_early=False)), ("k0_integrator", _twin(s, integrator="delayed"))):
                    if t in bounds:
                        twin_counts[name] += 1
                        if not np.array_equal(bounds[s], bounds[t]):
                            twin_failures[name].append(f"{spec} base={base} {s.label} vs {t.label}")
            if s.integrator == "when_known" and not s.use_early and s.correction == "none":
                t = _twin(s, integrator="delayed", use_early=True)
                if t in bounds:
                    twin_counts["none_off"] += 1
                    if not np.array_equal(bounds[s], bounds[t]):
                        twin_failures["none_off"].append(f"{spec} base={base} {s.label} vs {t.label}")
        del bounds
    feas = []
    for H, lvl in [(spec.horizon, spec.level)]:
        for s in specs:
            if s.has_window:
                feas.append({"horizon": H, "K": panel.K, "level": lvl, "window_offset": s.window_offset,
                             "tau": s.tau if s.correction in R.TAU_CORRECTIONS else 0.0})
    feas_rows = []
    for d in {tuple(sorted(f.items())) for f in feas}:
        d = dict(d)
        W = panel.K + int(d["window_offset"])
        out = M.d2_feasibility(W, 1 - float(d["level"]), float(d["tau"]), int(d["horizon"]), spec.stride)
        out.update({"level": float(d["level"]), "window_offset": int(d["window_offset"]), "family": spec.dgp,
                    "seed": spec.seed})
        feas_rows.append(out)
    prof["seconds_per_run"] = prof["calib_seconds"] / prof["n_runs"] if prof["n_runs"] else float("nan")
    return {"spec": spec, "summary": summary, "frames": frames, "twin_counts": twin_counts,
            "twin_failures": twin_failures, "feasibility": feas_rows, "seconds": time.perf_counter() - t0,
            "panel_seconds": panel.seconds, "n_origins": int(panel.origins.shape[0]), "n_events": len(panel.events),
            "n_events_by_set": n_complete, "event_diag": event_diag, "n_dgp_events_dropped": n_ev_dropped,
            "n_eval": n_eval,
            "fit_end_bar": panel.fit_end_bar, "profile": prof}


# =================================================================================== figures
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "axes.grid": True,
                         "grid.alpha": 0.25, "grid.linewidth": 0.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.2})
    return plt


def _save(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _ours_spec(cfg: dict) -> R.CalibratorSpec:
    o = cfg["figures"]["ours"]
    return R.CalibratorSpec(o["integrator"], o["correction"], float(o["eta"]), True, int(o["window_offset"]),
                            float(o["kappa"]), float(o["tau"]), o["deadband"], float(cfg["calibrators"]["cmax"]))


def _pick_cell(summary: pd.DataFrame, cfg: dict) -> dict:
    """The (family, base, horizon, level, seed) the single-cell figures use; falls back to what exists."""
    f = cfg["figures"]
    fam = f["dgp"] if f["dgp"] in set(summary["family"]) else min(set(summary["family"]))
    base = f["base"] if f["base"] in set(summary["base"]) else min(set(summary["base"]))
    hs = sorted(set(summary["horizon"]))
    H = int(f["horizon"]) if int(f["horizon"]) in hs else max(hs)
    lv = sorted(set(summary["level"]))
    level = float(f["level"]) if float(f["level"]) in lv else lv[0]
    return {"family": fam, "base": base, "horizon": H, "level": level, "seed": int(summary["seed"].min())}


def _sel(df: pd.DataFrame, **kw) -> pd.DataFrame:
    m = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    return df[m]


def _spec_rows(df: pd.DataFrame, s: R.CalibratorSpec) -> pd.DataFrame:
    """Rows of a summary / forecast table that belong to configuration `s` (ignoring the panel keys)."""
    k = s.key()
    m = (df["arm"] == k["arm"]) & np.isclose(df["eta"], k["eta"])
    if s.has_window:
        m &= (df["window_offset"] == k["window_offset"]) & np.isclose(df["kappa"], k["kappa"])
    if s.correction in R.TAU_CORRECTIONS:
        m &= np.isclose(df["tau"], k["tau"]) & (df["deadband"] == k["deadband"])
    return df[m]


def fig_shift_timeline(fc_all: pd.DataFrame, cfg: dict, cell: dict, out: Path) -> bool:
    plt = _mpl()
    ours = _ours_spec(cfg)
    none = ours.reference()
    cellfc = _sel(fc_all, family=cell["family"], base=cell["base"], horizon=cell["horizon"], level=cell["level"],
                  seed=cell["seed"])
    fo = _spec_rows(cellfc, ours).sort_values("issue_bar").reset_index(drop=True)
    fn = _spec_rows(cellfc, none).sort_values("issue_bar").reset_index(drop=True)
    if fo.empty or fn.empty:
        return False
    dgp = cell["family"]
    simcfg = R.make_sim_config(R.dgp_family(cfg, dgp), cell["seed"], int(cfg["n_days"]), R.sim_cfg_for(cfg, dgp),
                               R.regime_cfg_for(cfg, dgp))
    path = simulate_path(simcfg)
    ev = R.metric_events(path["events"])
    fe = fo[fo["in_eval"]]
    ups = ev[(ev["kind"] == "up") & (ev["bar"] >= int(fe["issue_bar"].iloc[0]))]
    if ups.empty:
        return False
    e_bar = int(ups["bar"].iloc[0])
    downs = ev[(ev["kind"] == "down") & (ev["bar"] > e_bar)]
    e_end = int(downs["bar"].iloc[0]) if len(downs) else e_bar + 288
    H, L = int(cell["horizon"]), int(cfg["metrics"]["L"])
    stride = int(cfg["stride"])
    j0 = int(np.searchsorted(fo["issue_bar"].to_numpy(), e_bar))
    lo, hi = max(j0 - 24, 0), min(j0 + L, len(fo))
    hrs = (fo["issue_bar"].to_numpy() - e_bar) / BARS_PER_HOUR
    x = path["x"]
    # ex-post detection of this burst by the protocol detector (review M1): first up event inside the burst
    pw = cfg.get("power", {}) or {}
    expost = {}
    for k in [float(v) for v in pw.get("k_mult", DEFAULT_K_MULT)]:
        evx = M.shift_events(x, simcfg.bars_per_day, k, median_days=int(pw.get("median_days", DEFAULT_MEDIAN_DAYS)),
                             min_separation=L * stride)
        hit = evx[(evx["kind"] == "up") & (evx["bar"] >= e_bar) & (evx["bar"] <= e_end + 288)]
        if len(hit):
            expost[k] = int(hit["bar"].iloc[0])
    fig, axes = plt.subplots(3, 1, figsize=(6.75, 6.0), sharex=True, constrained_layout=True)
    ax = axes[0]
    K = R.pending_count(H, stride)
    js = list(range(max(j0 - K - 1, 0), min(j0 + 3, len(fo))))
    shades = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, max(len(js), 2)))
    for shade, j in zip(shades, js):
        ib, eb, u = int(fo.loc[j, "issue_bar"]), int(fo.loc[j, "end_bar"]), math.exp(fo.loc[j, "log_upper"])
        bars = np.arange(ib + 1, eb + 1)
        S = np.cumsum(x[ib + 1: eb + 1])
        line, = ax.plot((bars - e_bar) / BARS_PER_HOUR, S / u, lw=1.0, alpha=0.9, color=shade)
        d = fo.loc[j, "detect_bar"]
        if np.isfinite(d):
            ax.plot((d - e_bar) / BARS_PER_HOUR, 1.0, marker="x", color=line.get_color(), ms=6)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_ylabel(r"$S_i(k)\,/\,u_i$ (partial sum / bound)")
    ax.text(0.01, 0.95, f"forecasts issued {len(js)} origins around the burst (light = earliest), {ours.arm}",
            transform=ax.transAxes, fontsize=6.5, va="top")
    ax.set_title(f"{cell['family']} seed {cell['seed']}: burst at bar {e_bar}, H = {H // BARS_PER_HOUR} h, "
                 f"level {cell['level']:.2f}; x = detection", fontsize=8)
    ax = axes[1]
    ax.plot(hrs[lo:hi], fo["theta"].to_numpy()[lo:hi], color=OKABE_ITO[6], ls="-", label=r"$\theta$ ours")
    ax.plot(hrs[lo:hi], fo["correction_c"].to_numpy()[lo:hi], color=OKABE_ITO[1], ls="--", label=r"$c$ ours")
    ax.plot(hrs[lo:hi], fn["theta"].to_numpy()[lo:hi], color=OKABE_ITO[0], ls=":", label=r"$\theta$ delayed/none")
    ax.set_ylabel("calibrator state (log units)")
    ax.legend(loc="upper left", ncol=3)
    ax = axes[2]
    ax.plot(hrs[lo:hi], fo["log_upper"].to_numpy()[lo:hi], color=OKABE_ITO[6], ls="-", label=f"ours ({ours.arm})")
    ax.plot(hrs[lo:hi], fn["log_upper"].to_numpy()[lo:hi], color=OKABE_ITO[0], ls=":", label="delayed/none")
    ax.plot(hrs[lo:hi], fo["oracle_log_upper"].to_numpy()[lo:hi], color=OKABE_ITO[2], ls="--", label="oracle")
    miss = fo["err"].to_numpy()[lo:hi] == 1
    ax.plot(hrs[lo:hi][miss], fo["log_upper"].to_numpy()[lo:hi][miss], ls="none", marker="|", color=OKABE_ITO[6],
            ms=5, label="miss (ours)")
    ax.set_ylabel(r"$\log u$ (log variance units)")
    ax.set_xlabel("hours since burst start")
    ax.legend(loc="upper left", ncol=2)
    for a in axes:
        a.axvspan(0.0, (e_end - e_bar) / BARS_PER_HOUR, color="0.85", alpha=0.6, lw=0)
        for i, (k, bar) in enumerate(sorted(expost.items())):
            a.axvline((bar - e_bar) / BARS_PER_HOUR, color=OKABE_ITO[7], lw=0.8, ls=["--", ":"][i % 2],
                      label=f"ex-post detection k={k:g}" if a is axes[1] else None)
    if expost:
        axes[1].legend(loc="upper left", ncol=3)
    axes[0].set_xlim(hrs[lo], hrs[hi - 1])
    _save(fig, out / "shift_timeline")
    return True


def fig_excess_misses(summary: pd.DataFrame, cfg: dict, cell: dict, out: Path) -> bool:
    plt = _mpl()
    hl = cfg.get("headline", {})
    s = summary[summary.apply(lambda r: R.in_subset(R.spec_from_row(r), hl), axis=1)]
    s = _sel(s, family=cell["family"], base=cell["base"], level=cell["level"], seed=cell["seed"])
    s = s[s["n_up_events"] > 0]
    Ks = sorted(set(s["K"]))
    if not Ks:
        return False
    event_set = str(s["h1_event_set"].iloc[0]) if "h1_event_set" in s.columns else DEFAULT_PRIMARY_EVENTS
    fig, axes = plt.subplots(1, len(Ks), figsize=(6.75, 3.6), sharey=True, squeeze=False, constrained_layout=True)
    for ax, K in zip(axes[0], Ks):
        d = s[s["K"] == K].copy()
        d["order"] = d["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
        d = d.sort_values(["order", "window_offset"]).reset_index(drop=True)
        labels = [f"{a} W=K+{w}" if w else a for a, w in zip(d["arm"], d["window_offset"])]
        y = np.arange(len(d))
        est = d["excess_diff_vs_none"].to_numpy(dtype=float)
        lo, hi = d["excess_diff_lo"].to_numpy(dtype=float), d["excess_diff_hi"].to_numpy(dtype=float)
        cols = [ARM_STYLE.get(a, (OKABE_ITO[0],))[0] for a in d["arm"]]
        ax.barh(y, est, color=cols, alpha=0.85, height=0.7)
        has_ci = np.isfinite(lo) & np.isfinite(hi)
        if has_ci.any():
            ax.errorbar(est[has_ci], y[has_ci], xerr=[est[has_ci] - lo[has_ci], hi[has_ci] - est[has_ci]], fmt="none",
                        ecolor="k", elinewidth=0.8, capsize=2)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6)
        n_ev = int(d["n_up_events"].iloc[0])
        ref = d[d["arm"] == "delayed/none"]
        base_ex = float(ref["excess_mean"].iloc[0]) if len(ref) else float("nan")
        ci_note = "" if has_ci.any() else f" (CI suppressed: < {MIN_EVENTS_FOR_CI} events)"
        ax.set_title(f"K = {K} (H = {int(d['horizon'].iloc[0]) // BARS_PER_HOUR} h), {n_ev} up events{ci_note}\n"
                     f"delayed/none: {base_ex:.1f} excess misses/event", fontsize=7)
    axes[0][0].invert_yaxis()
    fig.supxlabel("excess misses per event relative to delayed/none (misses; negative = fewer)", fontsize=8)
    fig.suptitle(f"Excess misses in the {cfg['metrics']['L']} origins after up events ({event_set}), "
                 f"{cell['family']} / {cell['base']}, level {cell['level']:.2f}, seed {cell['seed']}; event-level paired "
                 f"bootstrap {int(cfg['metrics']['bootstrap']['ci_level'] * 100)}% CI", fontsize=8)
    _save(fig, out / "excess_misses")
    return True


def fig_frontier(summary: pd.DataFrame, cfg: dict, cell: dict, out: Path) -> bool:
    plt = _mpl()
    hl = dict(cfg.get("headline", {}))
    hl.pop("eta", None)                       # sweep eta, fix the rest of the headline subset
    s = summary[summary.apply(lambda r: R.in_subset(R.spec_from_row(r), hl), axis=1)]
    s = _sel(s, family=cell["family"], base=cell["base"], horizon=cell["horizon"])
    if "window_offset" in hl:
        s = s[(s["window_offset"] == 0) | (s["window_offset"] == int(hl["window_offset"][0]))]
    arms = [a for a in ARM_ORDER if not a.endswith("[off]") and a in set(s["arm"])]
    levels = sorted(set(s["level"]))
    if s.empty or not arms:
        return False
    fig, axes = plt.subplots(1, len(levels), figsize=(6.75, 3.4), squeeze=False, constrained_layout=True)
    for ax, lv in zip(axes[0], levels):
        d = s[s["level"] == lv]
        for a in arms:
            g = d[d["arm"] == a].groupby("eta", as_index=False)[["exceedance", "mean_log_width"]].mean().sort_values("eta")
            col, ls, mk = ARM_STYLE[a]
            ax.plot(g["exceedance"], g["mean_log_width"], color=col, ls=ls, marker=mk, ms=4, label=a)
            for e, x_, y_ in zip(g["eta"], g["exceedance"], g["mean_log_width"]):
                ax.annotate(f"{e:g}", (x_, y_), fontsize=5, xytext=(2, 2), textcoords="offset points")
        ax.axvline(1 - lv, color="k", lw=0.8, ls="--")
        ax.set_xlabel(r"exceedance rate (nominal $\alpha$ dashed)")
        ax.set_title(f"level {lv:.2f}, K = {int(d['K'].iloc[0])}", fontsize=8)
    axes[0][0].set_ylabel("mean log bound (log variance units)")
    axes[0][-1].legend(fontsize=5.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(f"Width-coverage frontier over eta, {cell['family']} / {cell['base']}, mean over seeds "
                 f"(labels = eta)", fontsize=8)
    _save(fig, out / "frontier")
    return True


def fig_calm_coverage(summary: pd.DataFrame, cfg: dict, cell: dict, out: Path) -> bool:
    plt = _mpl()
    hl = cfg.get("headline", {})
    s = summary[summary.apply(lambda r: R.in_subset(R.spec_from_row(r), hl), axis=1)]
    s = _sel(s, family=cell["family"], base=cell["base"], level=cell["level"])
    if "window_offset" in hl:
        s = s[(s["window_offset"] == 0) | (s["window_offset"] == int(hl["window_offset"][0]))]
    if s.empty:
        return False
    Ks = sorted(set(s["K"]))
    segs = [("calm", "calm origins"), ("post_down", f"{cfg['metrics']['L']} origins after down events")]
    fig, axes = plt.subplots(len(segs), 1, figsize=(6.75, 4.8), sharex=True, squeeze=False, constrained_layout=True)
    arms = [a for a in ARM_ORDER if a in set(s["arm"])]
    x = np.arange(len(arms))
    wd = 0.8 / max(len(Ks), 1)
    for (seg, title), ax in zip(segs, axes[:, 0]):
        for i, K in enumerate(Ks):
            d = s[s["K"] == K]
            g = d.groupby("arm")[f"d4_{seg}_exc"].agg(["mean", "std", "count"]).reindex(arms)
            err = g["std"].fillna(0.0).to_numpy() if (g["count"] > 1).any() else None
            ax.bar(x + (i - (len(Ks) - 1) / 2) * wd, g["mean"], width=wd, yerr=err, capsize=2,
                   color=OKABE_ITO[[6, 2, 1][i % 3]], alpha=0.85, label=f"K = {K}")
        ax.axhline(1 - cell["level"], color="k", lw=0.8, ls="--")
        ax.set_ylabel("exceedance rate")
        ax.set_title(title, fontsize=8)
    axes[-1, 0].set_xticks(x)
    axes[-1, 0].set_xticklabels(arms, rotation=45, ha="right", fontsize=6)
    axes[0, 0].legend(loc="upper right")
    n_seeds = int(s["seed"].nunique())
    fig.suptitle(f"Conditional exceedance, {cell['family']} / {cell['base']}, level {cell['level']:.2f}; "
                 f"mean{' +/- sd' if n_seeds > 1 else ''} over {n_seeds} seed(s); dashed = nominal", fontsize=8)
    _save(fig, out / "calm_coverage")
    return True


def fig_lead_times(fc_all: pd.DataFrame, cfg: dict, cell: dict, out: Path) -> bool:
    plt = _mpl()
    ours = _ours_spec(cfg)
    d = _sel(fc_all, family=cell["family"], base=cell["base"], level=cell["level"])
    d = _spec_rows(d, ours)
    d = d[d["in_eval"] & ~d["void"] & np.isfinite(d["detect_bar"].to_numpy(dtype=float))]
    d = d[(d["end_bar"] - d["detect_bar"]) > 0]
    Ks = sorted(set(d["K"]))
    if d.empty:
        return False
    fig, axes = plt.subplots(1, len(Ks), figsize=(6.75, 3.0), squeeze=False, constrained_layout=True)
    for ax, K in zip(axes[0], Ks):
        g = d[d["K"] == K]
        lead_h = (g["end_bar"] - g["detect_bar"]).to_numpy(dtype=float) / BARS_PER_HOUR
        H_h = int(g["horizon"].iloc[0]) // BARS_PER_HOUR
        ax.hist(lead_h, bins=np.arange(0, H_h + 1.0, max(H_h / 24, 1 / BARS_PER_HOUR)), color=OKABE_ITO[6], alpha=0.85)
        ax.axvline(np.median(lead_h), color="k", ls="--", lw=0.8, label=f"median {np.median(lead_h):.1f} h")
        ax.set_ylabel("early-confirmed misses (count)")
        ax.set_title(f"K = {K} (H = {H_h} h), n = {lead_h.size}, {g['seed'].nunique()} seed(s)", fontsize=8)
        ax.legend()
    fig.supxlabel("lead time at early detection (hours before the horizon)", fontsize=8)
    fig.suptitle(f"Early-detection lead times, {ours.arm}, {cell['family']} / {cell['base']}, level {cell['level']:.2f}", fontsize=8)
    _save(fig, out / "lead_times")
    return True


# ===================================================================================== tables
COMPACT_COLS = {"exceedance": "exc", "mean_log_width": "width", "quantile_score_log": "score", "d4_calm_exc": "exc_calm",
                "d4_post_down_exc": "exc_pdown", "d6_all_gap": "gap_oracle", "d6_all_gap_persist": "gap_persist",
                "excess_mean": "excess/ev", "excess_diff_vs_none": "dexcess", "excess_diff_vs_off": "dexc_off",
                "d5_diff": "d5", "recover_median": "recover", "lead_bars_q50": "lead_q50",
                "d1_all_mean_c": "mean_c", "lemma_ii_max_ratio": "lemma_ratio"}


def _headline_rows(summary: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    hl = cfg.get("headline", {})
    s = summary[summary.apply(lambda r: R.in_subset(R.spec_from_row(r), hl), axis=1)].copy()
    if "window_offset" in hl:
        s = s[(s["window_offset"] == 0) | (s["window_offset"] == int(hl["window_offset"][0]))]
    s["order"] = s["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
    return s


def _compact_block(s: pd.DataFrame) -> str:
    """Mean over the cells of a block per level x K x arm. Per-cell CI bounds are NOT averaged (the mean of
    bounds is not a bound of the mean): `dexc_ci<0` / `doff_ci<0` give the share of cells (with a CI) whose
    event-level interval lies entirely below 0, and `n_cells` the number of cells averaged."""
    s = s.copy()
    for hi, name in (("excess_diff_hi", "dexc_ci<0"), ("excess_diff_off_hi", "doff_ci<0")):
        if hi in s.columns:
            s[name] = np.where(np.isfinite(s[hi]), (s[hi] < 0).astype(float), np.nan)
    cols = {k: v for k, v in COMPACT_COLS.items() if k in s.columns}
    extra = [c for c in ("dexc_ci<0", "doff_ci<0") if c in s.columns]
    grp = s.groupby(["level", "K", "arm", "order"], as_index=False)
    g = grp[list(cols) + extra].mean()
    g["n_cells"] = grp.size()["size"].to_numpy()
    g = g.sort_values(["level", "K", "order"]).drop(columns="order").rename(columns=cols)
    fmt = {c: "{:.3f}".format for c in g.columns if g[c].dtype.kind == "f" and c not in ("level",)}
    return g.to_string(index=False, formatters=fmt)


def compact_table(summary: pd.DataFrame, cfg: dict) -> str:
    """Headline subset per level x K x arm, one block per base (review m13) and a pooled block over the
    NON-oracle bases (the oracle base is calibrated by construction and must not enter pooled numbers)."""
    s = _headline_rows(summary, cfg)
    if s.empty:
        return "(no rows)"
    blocks = []
    for base in sorted(set(s["base"])):
        sb = s[s["base"] == base]
        blocks.append(f"--- base = {base}: mean over {sb['family'].nunique()} DGP(s) x {sb['seed'].nunique()} seed(s)")
        blocks.append(_compact_block(sb))
    pooled = s[s["base"] != "oracle"]
    if len(pooled):
        blocks.append(f"--- pooled over non-oracle bases {sorted(set(pooled['base']))}: mean over DGPs x bases x seeds")
        blocks.append(_compact_block(pooled))
    return "\n".join(blocks)


def _interp_at(x: np.ndarray, y: np.ndarray, x0: float) -> tuple[float, int]:
    """Linear interpolation of y at x = x0 along the sequence (x, y): an exact hit, else the first consecutive
    pair bracketing x0. Returns (value, index of the first point used); NaN if nothing brackets x0."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    pos = np.flatnonzero(ok)
    x, y = x[ok], y[ok]
    hit = np.flatnonzero(np.isclose(x, x0, atol=1e-12))
    if hit.size:
        return float(y[hit[0]]), int(pos[hit[0]])
    for i in range(x.size - 1):
        if (x[i] - x0) * (x[i + 1] - x0) < 0:
            t = (x0 - x[i]) / (x[i + 1] - x[i])
            return float(y[i] + t * (y[i + 1] - y[i])), int(pos[i])
    return float("nan"), -1


H2_KEYS = ["family", "base", "horizon", "K", "level", "seed", "arm", "integrator", "correction", "use_early",
           "window_offset", "kappa", "tau", "deadband"]


def h2_matched_width(summary: pd.DataFrame) -> pd.DataFrame:
    """H2 (review m16): for every arm / window configuration, the mean log width interpolated at exceedance =
    alpha along its eta sweep (matched-coverage width), with the delayed/none reference of the same cell and
    the difference. NaN when the sweep does not bracket alpha (e.g. a single eta)."""
    rows = []
    if summary.empty:
        return pd.DataFrame(columns=H2_KEYS + ["n_eta", "width_at_alpha", "eta_lo", "eta_hi"])
    for key, g in summary.groupby(H2_KEYS, dropna=False, sort=True):
        g = g.sort_values("eta")
        alpha = 1.0 - float(g["level"].iloc[0])
        w, i = _interp_at(g["exceedance"].to_numpy(), g["mean_log_width"].to_numpy(), alpha)
        etas = g["eta"].to_numpy(dtype=float)
        row = dict(zip(H2_KEYS, key))
        row.update({"n_eta": len(g), "width_at_alpha": w,
                    "eta_lo": float(etas[i]) if i >= 0 else np.nan,
                    "eta_hi": float(etas[min(i + 1, len(etas) - 1)]) if i >= 0 else np.nan})
        rows.append(row)
    out = pd.DataFrame(rows)
    cell = ["family", "base", "horizon", "K", "level", "seed"]
    ref = out[out["arm"] == "delayed/none"][cell + ["width_at_alpha"]].rename(columns={"width_at_alpha": "width_at_alpha_ref"})
    out = out.merge(ref, on=cell, how="left")
    out["width_diff_at_alpha"] = out["width_at_alpha"] - out["width_at_alpha_ref"]
    return out


def h2_table(h2: pd.DataFrame) -> str:
    """Compact H2 print: mean matched-coverage width difference vs delayed/none per level x K x arm x W-K over
    the non-oracle bases, with the number of cells where the sweep bracketed alpha."""
    if h2.empty:
        return "(no rows)"
    d = h2[h2["base"] != "oracle"].copy()
    d["order"] = d["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
    g = d.groupby(["level", "K", "arm", "window_offset", "order"], as_index=False).agg(
        width_at_alpha=("width_at_alpha", "mean"), dwidth_vs_none=("width_diff_at_alpha", "mean"),
        n_cells=("width_at_alpha", "size"), n_bracketed=("width_at_alpha", "count"))
    g = g[g["n_bracketed"] > 0]
    if g.empty:
        return "(no eta sweep brackets alpha in this run: H2 needs >= 2 etas per arm, see h2_matched_width.csv)"
    g = g.sort_values(["level", "K", "order", "window_offset"]).drop(columns="order").rename(columns={"window_offset": "W-K"})
    fmt = {c: "{:.4f}".format for c in ("width_at_alpha", "dwidth_vs_none")}
    return g.to_string(index=False, formatters=fmt)


# ======================================================================================= main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "sim_study.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--quick", action="store_true", help="2 DGPs x 2 bases x 1 seed x K in {0, 5}, ~60k bars")
    ap.add_argument("--workers", type=int, default=0, help="parallel panels (0 = min(8, cpu_count))")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    cfg = R.load_study_config(args.config, quick=args.quick)
    cfg["seeds"] = [args.seed + i for i in range(int(cfg["n_seeds"]))]
    run_dir = R.make_run_dir(args.out, "sim_study", args.seed, args.quick)
    meta = R.base_meta(ROOT, run_dir, args.seed, cfg, sys.argv)
    grid_map = R.bakeoff_grid(cfg)
    grid = R.calibrator_grid(grid_map)
    sizes_full = R.family_sizes(cfg["calibrators"])
    sizes_bakeoff = R.family_sizes(grid_map, cfg.get("bakeoff")) if cfg.get("bakeoff") else {}
    budget_equal = len(set(sizes_bakeoff.values())) == 1 if sizes_bakeoff else False
    jobs = [(R.PanelSpec(R.dgp_family(cfg, d), seed, int(H), float(lv), int(cfg["stride"]), dgp=str(d)), cfg)
            for d in cfg["dgps"] for seed in cfg["seeds"] for H in cfg["horizons"] for lv in cfg["levels"]]
    print(f"run_dir={run_dir}\nconfigs={len(grid)} (study grid {sum(sizes_full.values())} + 'none' bake-off etas) "
          f"panels={len(jobs)} bases={cfg['bases']} cells={len(grid) * len(jobs) * len(cfg['bases'])} "
          f"store_forecasts={cfg['store_forecasts']}\nbake-off budget per family: {sizes_bakeoff} equal={budget_equal}",
          flush=True)
    meta.update({"n_calibrator_configs": len(grid), "n_panels": len(jobs), "n_cells": len(grid) * len(jobs) * len(cfg["bases"]),
                 "family_sizes": {"full_grid": sizes_full, "bakeoff": sizes_bakeoff, "bakeoff_equal": budget_equal}})

    import os

    import pyarrow as pa
    import pyarrow.parquet as pq

    workers = args.workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    summary_rows: list[dict] = []
    feas_rows: list[dict] = []
    twin_counts = {"k0_onoff": 0, "k0_integrator": 0, "none_off": 0}
    twin_failures: dict[str, list[str]] = {"k0_onoff": [], "k0_integrator": [], "none_off": []}
    panel_log: list[dict] = []
    writer = None
    fc_keep: list[pd.DataFrame] = []       # frames kept in memory for the figures: ours + delayed/none, figure DGP/base
    fig_family = cfg["figures"]["dgp"] if cfg["figures"]["dgp"] in cfg["dgps"] else cfg["dgps"][0]
    fig_base = cfg["figures"]["base"] if cfg["figures"]["base"] in cfg["bases"] else cfg["bases"][0]
    fig_specs = {_ours_spec(cfg), _ours_spec(cfg).reference()}
    n_fc_rows = 0

    def consume(res: dict) -> None:
        nonlocal writer, n_fc_rows
        summary_rows.extend(res["summary"])
        feas_rows.extend(res["feasibility"])
        for k in twin_counts:
            twin_counts[k] += res["twin_counts"][k]
            twin_failures[k].extend(res["twin_failures"][k])
        sp = res["spec"]
        pr = res["profile"]
        panel_log.append({"family": sp.dgp, "regime_family": sp.family, "seed": sp.seed, "horizon": sp.horizon,
                          "level": sp.level, "seconds": res["seconds"],
                          **{f"sec_{k}": v for k, v in res["panel_seconds"].items()},
                          "n_origins": res["n_origins"], "n_eval": res["n_eval"], "n_events": res["n_events"],
                          **{f"n_up_{k}": v for k, v in res["n_events_by_set"].items()},
                          "n_dgp_events_dropped": res["n_dgp_events_dropped"], "fit_end_bar": res["fit_end_bar"],
                          "n_dgp_bursts": next(iter(res["event_diag"].values()), {}).get("n_bursts", 0),
                          **{f"n_up_all_{k}": d["n_up"] for k, d in res["event_diag"].items()},
                          **{f"n_up_in_burst_{k}": d["n_in_burst"] for k, d in res["event_diag"].items()},
                          **{f"n_bursts_detected_{k}": d["n_bursts_detected"] for k, d in res["event_diag"].items()},
                          **{f"lag_median_h_{k}": d["median_lag_hours"] for k, d in res["event_diag"].items()},
                          "n_calibrator_runs": pr["n_runs"], "sec_calibrators": pr["calib_seconds"],
                          "sec_per_calibrator_run": pr["seconds_per_run"], "sec_metrics": pr["metrics_seconds"],
                          "sec_d5": pr["d5_seconds"]})
        for fr in res["frames"]:
            tbl = pa.Table.from_pandas(fr, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(run_dir / "forecasts.parquet", tbl.schema, compression="zstd")
            writer.write_table(tbl)
            n_fc_rows += len(fr)
            if (fr["family"].iloc[0], fr["base"].iloc[0]) == (fig_family, fig_base) and R.spec_from_row(fr.iloc[0]) in fig_specs:
                fc_keep.append(fr)
        ev_str = " ".join(f"{k}={v}" for k, v in res["n_events_by_set"].items())
        print(f"  panel {sp.dgp:10s} seed={sp.seed} H={sp.horizon:3d} level={sp.level:.2f}: "
              f"{res['seconds']:6.1f}s origins={res['n_origins']} up events [{ev_str}] "
              f"oracle={res['panel_seconds']['oracle']:.1f}s calibrators={pr['calib_seconds']:.1f}s "
              f"({pr['seconds_per_run'] * 1000:.0f} ms/run) metrics={pr['metrics_seconds']:.1f}s d5={pr['d5_seconds']:.1f}s", flush=True)

    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            consume(run_panel(job))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
            for res in ex.map(run_panel, jobs):
                consume(res)
    if writer is not None:
        writer.close()

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(run_dir / "summary.csv", index=False)
    feas = pd.DataFrame(feas_rows).drop_duplicates(subset=["horizon", "level", "window", "tau"]) if feas_rows else pd.DataFrame()
    feas.to_csv(run_dir / "feasibility.csv", index=False)
    panels = pd.DataFrame(panel_log)
    panels.to_csv(run_dir / "panels.csv", index=False)
    h2 = h2_matched_width(summary) if len(summary) else pd.DataFrame()
    h2.to_csv(run_dir / "h2_matched_width.csv", index=False)

    figs = {}
    if not args.no_figures and len(summary):
        fig_dir = run_dir / "figures"
        fig_dir.mkdir(exist_ok=True)
        cell = _pick_cell(summary, cfg)
        fc_all = pd.concat(fc_keep, ignore_index=True) if fc_keep else pd.DataFrame(columns=FC_COLUMNS)
        figs = {"shift_timeline": fig_shift_timeline(fc_all, cfg, cell, fig_dir) if len(fc_all) else False,
                "excess_misses": fig_excess_misses(summary, cfg, cell, fig_dir),
                "frontier": fig_frontier(summary, cfg, cell, fig_dir),
                "calm_coverage": fig_calm_coverage(summary, cfg, cell, fig_dir),
                "lead_times": fig_lead_times(fc_all, cfg, cell, fig_dir) if len(fc_all) else False}
        meta["figure_cell"] = cell

    # ---- gate checks (printed, recorded, then asserted so the outputs survive for inspection)
    integ = summary[summary["integrator"] != "none"] if len(summary) else summary
    n_lemma_fail_i = int((~integ["lemma_i_ok"]).sum()) if len(integ) else 0
    n_lemma_fail_ii = int((~integ["lemma_ii_ok"]).sum()) if len(integ) else 0
    max_ratio = float(integ["lemma_ii_max_ratio"].max()) if len(integ) else float("nan")
    gate = {"n_integrator_runs": len(integ), "lemma_i_failures": n_lemma_fail_i, "lemma_ii_failures": n_lemma_fail_ii,
            "lemma_ii_max_ratio": max_ratio,
            "k0_twin_pairs": twin_counts["k0_onoff"], "k0_twin_failures": twin_failures["k0_onoff"],
            "k0_integrator_pairs": twin_counts["k0_integrator"], "k0_integrator_failures": twin_failures["k0_integrator"],
            "none_off_twin_pairs": twin_counts["none_off"], "none_off_twin_failures": twin_failures["none_off"],
            "bakeoff_budget_equal": budget_equal, "bakeoff_family_sizes": sizes_bakeoff}
    # ---- profiling line (review m11): seconds per calibrator run and per panel
    profiling = {}
    if len(panels):
        n_runs = int(panels["n_calibrator_runs"].sum())
        profiling = {"n_calibrator_runs": n_runs,
                     "seconds_per_calibrator_run_mean": float(panels["sec_calibrators"].sum() / max(n_runs, 1)),
                     "seconds_per_calibrator_run_by_panel": {f"{r.family}/seed{r.seed}/H{r.horizon}/{r.level:.2f}": float(r.sec_per_calibrator_run)
                                                             for r in panels.itertuples(index=False)},
                     "seconds_per_panel_mean": float(panels["seconds"].mean()), "seconds_per_panel_max": float(panels["seconds"].max()),
                     "seconds_calibrators_total": float(panels["sec_calibrators"].sum()),
                     "seconds_metrics_total": float(panels["sec_metrics"].sum()), "seconds_d5_total": float(panels["sec_d5"].sum()),
                     "seconds_oracle_total": float(panels["sec_oracle"].sum())}
    meta.update({"gate": gate, "figures": figs, "n_forecast_rows": n_fc_rows, "elapsed_seconds": time.perf_counter() - t_start,
                 "workers": workers, "profiling": profiling,
                 "event_sets": {"primary": str((cfg.get("bakeoff") or {}).get("event_set", DEFAULT_PRIMARY_EVENTS)),
                                "k_mult": [float(k) for k in (cfg.get("power") or {}).get("k_mult", DEFAULT_K_MULT)],
                                "median_days": int((cfg.get("power") or {}).get("median_days", DEFAULT_MEDIAN_DAYS)),
                                "min_events_for_ci": MIN_EVENTS_FOR_CI}})
    R.write_meta(run_dir, meta)

    lines = ["=== D2 feasibility (per horizon / level / W / tau) ==="]
    if len(feas):
        lines.append(feas[["horizon", "K", "level", "window", "tau", "P_calm", "R_calm", "tighten_feasible", "min_window",
                           "p_tighten_null", "p_tighten_v2_null"]].sort_values(["horizon", "level", "window", "tau"]).to_string(index=False))
    primary = str((cfg.get("bakeoff") or {}).get("event_set", DEFAULT_PRIMARY_EVENTS))
    lines += ["", ("=== compact table: headline subset per base, then pooled over non-oracle bases (per level, K, arm); "
                   f"H1 columns use event set '{primary}', CI = event-level paired bootstrap ==="),
              compact_table(summary, cfg) if len(summary) else "(no rows)", "",
              ("=== H2 matched-coverage width (mean log width at exceedance = alpha along the eta sweep) minus "
               "delayed/none; non-oracle bases ==="), h2_table(h2), "",
              ("=== ex-post event sets vs the scheduled bursts of the DGP (precision = share of ex-post up events inside "
               "a scheduled burst; recall = scheduled bursts with a detection; per DGP entry, pooled over seeds) ==="),
              event_diag_table(panels), "",
              "=== gate checks ===",
              (f"Lemma 1 (i) failures: {n_lemma_fail_i} / {len(integ)} integrator runs; (ii) failures: {n_lemma_fail_ii}; "
               f"max deviation/bound ratio in (ii): {max_ratio:.3f}"),
              f"use_early on/off twins at K = 0: {twin_counts['k0_onoff']} pairs compared, {len(twin_failures['k0_onoff'])} differ",
              f"delayed/X vs when_known/X at K = 0: {twin_counts['k0_integrator']} pairs compared, {len(twin_failures['k0_integrator'])} differ",
              (f"when_known/none[off] vs delayed/none (sanity twin, every K): {twin_counts['none_off']} pairs compared, "
               f"{len(twin_failures['none_off'])} differ"),
              f"bake-off budget per family equal: {budget_equal} {sizes_bakeoff}"]
    if profiling:
        lines.append(f"profiling: {profiling['seconds_per_calibrator_run_mean'] * 1000:.1f} ms per calibrator run "
                     f"({profiling['n_calibrator_runs']} runs), {profiling['seconds_per_panel_mean']:.1f} s per panel "
                     f"(metrics {profiling['seconds_metrics_total']:.0f} s of which D5 {profiling['seconds_d5_total']:.0f} s)")
    text = "\n".join(lines)
    (run_dir / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    print(f"wrote {run_dir} ({n_fc_rows} forecast rows, {len(summary)} summary rows, {meta['elapsed_seconds']:.0f}s)")
    assert n_lemma_fail_i == 0 and n_lemma_fail_ii == 0, "Lemma 1 violated in an integrator run (see summary.csv)"
    assert not twin_failures["k0_onoff"], f"use_early on/off differ at K = 0: {twin_failures['k0_onoff'][:5]}"
    assert not twin_failures["k0_integrator"], f"delayed/X and when_known/X differ at K = 0: {twin_failures['k0_integrator'][:5]}"
    assert not twin_failures["none_off"], f"when_known/none[off] and delayed/none differ: {twin_failures['none_off'][:5]}"
    assert budget_equal, f"bake-off budget is not equal across families: {sizes_bakeoff}"
    return 0


if __name__ == "__main__":
    sys.exit(main())
