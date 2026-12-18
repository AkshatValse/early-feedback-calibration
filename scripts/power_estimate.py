#!/usr/bin/env python
"""Power estimate for H1 (docs/phase_plan.md task 2.9; docs/phase0_review.md section 5 item 1).

The H1 test unit is the ex-post upward shift event (evf.metrics.shift_events: trailing 24h RV > k x the
median of the 30 days before it, k in {2, 3}; same-kind events closer than L x stride bars are dropped so the
L = 72-origin post-shift windows never overlap). The minimum detectable paired difference in excess misses
(ours minus delayed/none at the same eta) at `power` under Holm over the n_tests primary tests (Holm's most
stringent step = Bonferroni, alpha_H = alpha_family / n_tests) is

    one-sided, PRIMARY (H1 is directional: ours has fewer excess misses; protocol item 4)
        MDD_1 = (z_{1 - alpha_H} + z_{power}) sigma_d / sqrt(n)
    two-sided, reported alongside
        MDD_2 = (z_{1 - alpha_H / 2} + z_{power}) sigma_d / sqrt(n)

each also with t_{n-1} quantiles; sigma_d is the standard deviation over events of the per-event difference
and n the number of complete up events.

Modes
  simulation (default)   step_up DGP, two simulated years per seed, fitted_pre_shift base: runs ours and the
                         reference and estimates sigma_d (the quantity this mode contributes). Its event
                         COUNT is set by the DGP's burst calendar, not by data (methods review M3): it is a
                         diagnostic, and the MDD is also given per unit sigma_d.
  x-only (--x BARS)      the protocol detector on real bars (parquet with columns close_time, x, missing and
                         optionally symbol; one series per symbol on the full 5-minute grid, as
                         scripts/build_dataset.py writes data/processed/bars_val.parquet): ex-post event
                         counts per k, per symbol and pooled, the detector warm-up ((median_days + 2) x
                         bars_per_day - 1 bars at the start of each series) and the detector-blind fraction
                         (bars whose trailing windows contain a NaN bar). No calibrator runs: sigma_d is NOT
                         estimated here. With --sigma-from POWER_JSON (a simulation run's power.json) the
                         simulated sigma_d per (k, horizon, level) is combined with the pooled validation count
                         into an MDD labelled sigma_d_source = simulation:<run_id>. Any path containing the
                         substring 'processed/test' (conservative: also e.g. processed/testing) or flagged by
                         evf.sealed.is_sealed_path is refused, before anything is read or written, unless
                         EVF_FINAL_EVAL == "1" (CLAUDE.md rule 1).
  validation forecasts   --fc FORECASTS --x BARS --ours QUERY --ref QUERY (implemented, not run in Phase 2):
                         per-event differences from a per-forecast parquet in the evf.metrics convention.

Outputs under --out/<run_id>/: power.json (also printed), events.csv, per_event.csv (not in x-only mode),
meta.json with a `profiling` entry (seconds per calibrator run and per panel; methods review m11).
In simulation mode every event and per-event difference also carries `near` (the event lies within NEAR_DAYS = 4 days
after the start of a scheduled DGP up / jump event), and each power.json cell reports mean_d / sigma_d / n for the
`near` and `calm` strata beside the pooled values (mean_d_near, sigma_d_near, n_near, mean_d_calm, sigma_d_calm,
n_calm; descriptive: the pooled values stay primary).

Usage:
    .venv/bin/python scripts/power_estimate.py --config configs/sim_study.yaml --seed 0 --out results [--quick]
    .venv/bin/python scripts/power_estimate.py --x data/processed/bars_val.parquet --out results \\
        [--sigma-from results/power_<run>/power.json]
    .venv/bin/python scripts/power_estimate.py --fc results/<run>/forecasts.parquet --x data/processed/bars_val.parquet \\
        --ours 'arm == "when_known/gated" and eta == 0.02 and window_offset == 24' --ref 'arm == "delayed/none" and eta == 0.02'
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evf.metrics as M
import evf.sim_runner as R

#: A path containing this (case-insensitive, '/' separated) lies in the sealed test set.
SEALED_MARKER = "processed/test"
FINAL_EVAL_ENV = "EVF_FINAL_EVAL"
FINAL_EVAL_VALUE = "1"
PRIMARY_SIDEDNESS = "one_sided"
BARS_COLUMNS = ("close_time", "x", "missing")
MIN_EVENTS_FOR_CI = 5             # protocol: the event-level CI is suppressed below this count
NEAR_DAYS = 4.0                   # 'near' a scheduled DGP up / jump event = within this many days after its start


# ------------------------------------------------------------------------------------ sealed guard
def refuse_sealed_path(path: str | os.PathLike, environ: Mapping[str, str] | None = None) -> Path:
    """CLAUDE.md rule 1: raise PermissionError when `path` (as given or resolved) contains 'processed/test',
    or when evf.sealed.is_sealed_path flags it, unless EVF_FINAL_EVAL == "1" in `environ` (default
    os.environ). Returns Path(path). Never reads the file."""
    env = os.environ if environ is None else environ
    p = Path(path)
    candidates = [p.as_posix()]
    try:
        candidates.append(p.resolve().as_posix())
    except (OSError, RuntimeError):
        pass
    sealed = any(SEALED_MARKER in c.lower() for c in candidates)
    if not sealed:
        try:
            from evf import sealed as SE

            sealed = bool(SE.is_sealed_path(p))
        except (ImportError, AttributeError):
            pass
    if sealed and env.get(FINAL_EVAL_ENV) != FINAL_EVAL_VALUE:
        raise PermissionError(f"{p}: lies in the sealed test set (CLAUDE.md rule 1); only scripts/final_eval.py with "
                              f"{FINAL_EVAL_ENV}={FINAL_EVAL_VALUE} may read it")
    return p


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------- MDD algebra
def z_sum(alpha_h: float, power: float, two_sided: bool) -> float:
    """z_{1 - alpha_H} (one-sided) or z_{1 - alpha_H / 2} (two-sided), plus z_{power}."""
    tail = alpha_h / 2.0 if two_sided else alpha_h
    return float(stats.norm.ppf(1.0 - tail) + stats.norm.ppf(power))


def mdd(sigma_d: float, n: int, alpha_h: float, power: float, two_sided: bool = True) -> dict[str, float]:
    """Minimum detectable paired mean difference at `power` for a test at level alpha_h, with normal and
    t_{n-1} quantiles. `two_sided=False` is the one-sided (primary) version; the default keeps the original
    two-sided behaviour."""
    if not (n >= 2 and np.isfinite(sigma_d)):
        return {"normal": float("nan"), "t": float("nan")}
    tail = alpha_h / 2.0 if two_sided else alpha_h
    z = stats.norm.ppf(1 - tail) + stats.norm.ppf(power)
    t = stats.t.ppf(1 - tail, n - 1) + stats.t.ppf(power, n - 1)
    return {"normal": float(z * sigma_d / math.sqrt(n)), "t": float(t * sigma_d / math.sqrt(n))}


def mdd_both(sigma_d: float, n: int, alpha_h: float, power: float) -> dict[str, Any]:
    """One-sided (primary) and two-sided MDDs at n events."""
    return {"one_sided": mdd(sigma_d, n, alpha_h, power, two_sided=False),
            "two_sided": mdd(sigma_d, n, alpha_h, power, two_sided=True),
            "primary": PRIMARY_SIDEDNESS, "n": int(n)}


def mdd_per_sigma(n: int, alpha_h: float, power: float) -> dict[str, float]:
    """MDD / sigma_d with normal quantiles (multiply by any sigma_d); NaN below two events."""
    if n < 2:
        return {"one_sided": float("nan"), "two_sided": float("nan")}
    return {"one_sided": z_sum(alpha_h, power, False) / math.sqrt(n),
            "two_sided": z_sum(alpha_h, power, True) / math.sqrt(n)}


def _alpha_power(cfg: dict) -> tuple[float, float]:
    pw = cfg["power"]
    return float(pw["alpha_family"]) / int(pw["n_tests"]), float(pw["power"])


# ----------------------------------------------------------------------------------------- events
def protocol_events(x: np.ndarray, bars_per_day: int, k_mult: float, median_days: int, L: int, stride: int,
                    first_bar: int) -> pd.DataFrame:
    """Up events by the protocol definition with non-overlapping post-shift windows (>= L * stride bars apart),
    at or after `first_bar` (the first evaluation origin)."""
    ev = M.shift_events(x, bars_per_day, k_mult, median_days=median_days, min_separation=L * stride)
    ev = ev[(ev["kind"] == "up") & (ev["bar"] >= first_bar)].reset_index(drop=True)
    return ev


def per_event_differences(fe_ours: pd.DataFrame, fe_ref: pd.DataFrame, events: pd.DataFrame, L: int,
                          alpha: float) -> pd.DataFrame:
    """Per complete up event: excess misses of ours and of the reference and their difference."""
    a = M.excess_misses_after(fe_ours, events, L, alpha)
    b = M.excess_misses_after(fe_ref, events, L, alpha)
    out = a[["event", "bar", "j0", "n_valid", "misses", "excess"]].merge(
        b[["event", "misses", "excess"]], on="event", suffixes=("_ours", "_ref"))
    out["d"] = out["excess_ours"] - out["excess_ref"]
    return out


def near_scheduled_event(bars, starts, window_bars: int) -> np.ndarray:
    """Boolean per bar: lies in [s, s + window_bars] for some scheduled start bar s (an empty `starts` -> all False)."""
    b = np.asarray(bars, dtype=np.int64)
    s = np.sort(np.asarray(starts, dtype=np.int64))
    if b.size == 0 or s.size == 0:
        return np.zeros(b.shape, dtype=bool)
    idx = np.searchsorted(s, b, side="right") - 1          # latest scheduled start at or before each bar
    return (idx >= 0) & (b - s[np.maximum(idx, 0)] <= int(window_bars))


def _ours_spec(cfg: dict) -> R.CalibratorSpec:
    o = cfg["power"]["ours"]
    return R.CalibratorSpec(o["integrator"], o["correction"], float(o["eta"]), True, int(o["window_offset"]),
                            float(o["kappa"]), float(o["tau"]), o["deadband"], float(cfg["calibrators"]["cmax"]))


# ------------------------------------------------------------------------------- simulation mode
def simulate_mode(cfg: dict, seeds: list[int]) -> tuple[list[dict], list[dict], pd.DataFrame, list[dict]]:
    """Simulation: per-(k, seed) event counts, per-(k, H, level, seed, event) differences, the events and a
    per-panel profiling list (build seconds, seconds per calibrator run)."""
    pw, mcfg = cfg["power"], cfg["metrics"]
    L, stride = int(mcfg["L"]), int(cfg["stride"])
    dgp = str(pw["dgp"])
    family = R.dgp_family(cfg, dgp) if hasattr(R, "dgp_family") else dgp
    sim_cfg = R.sim_cfg_for(cfg, dgp) if hasattr(R, "sim_cfg_for") else cfg["sim"]
    bpd = int(sim_cfg["bars_per_day"])
    ours = _ours_spec(cfg)
    ref = ours.reference()
    counts, diffs, ev_rows, profiling = [], [], [], []
    for seed in seeds:
        panels: dict[tuple[int, float], R.Panel] = {}
        for H in pw["horizons"]:
            for lv in cfg["levels"]:
                spec = R.PanelSpec(family, seed, int(H), float(lv), stride)
                panels[(int(H), float(lv))] = R.build_panel(
                    spec, int(pw["n_days"]), sim_cfg, R.regime_cfg_for(cfg, dgp), bases=[pw["base"]],
                    base_cfg=cfg["base_params"], fit_days=float(cfg["origins"]["fit_days"]),
                    burnin_days=float(cfg["origins"]["burnin_days"]), n_mc=int(cfg["base_params"]["oracle"]["n_mc"]))
        any_panel = next(iter(panels.values()))
        x = any_panel.x
        first_eval = int(any_panel.origins[any_panel.eval_mask].min())
        years = int(pw["n_days"]) / 365.0
        runs: dict[tuple[int, float], tuple[pd.DataFrame, pd.DataFrame, float, int]] = {}
        for (H, lv), panel in panels.items():          # the calibrator runs do not depend on k: run once
            b = panel.bases[pw["base"]]
            ro = R.run_calibrator(x, panel.origins, b, ours, panel.alpha, H, stride, panel.regime,
                                  panel.oracle_log_upper, panel.eval_mask)
            rr = R.run_calibrator(x, panel.origins, b, ref, panel.alpha, H, stride, panel.regime,
                                  panel.oracle_log_upper, panel.eval_mask)
            runs[(H, lv)] = (ro.fc[ro.fc["in_eval"]].reset_index(drop=True),
                             rr.fc[rr.fc["in_eval"]].reset_index(drop=True), panel.alpha, panel.K)
            profiling.append({"seed": seed, "horizon": H, "level": lv, "n_origins": int(panel.origins.shape[0]),
                              "n_eval": int(panel.eval_mask.sum()), "build_seconds": float(sum(panel.seconds.values())),
                              **{f"build_{k}_seconds": float(v) for k, v in panel.seconds.items()},
                              "n_runs": 2, "calibrator_seconds_ours": float(ro.seconds),
                              "calibrator_seconds_ref": float(rr.seconds),
                              "calibrator_seconds_per_run": float(ro.seconds + rr.seconds) / 2.0})
        sched = any_panel.events.loc[any_panel.events["kind"] == "up", "bar"].to_numpy()     # scheduled up / jump / spike starts
        near_bars = round(float(pw.get("near_days", NEAR_DAYS)) * bpd)
        for k in pw["k_mult"]:
            ev = protocol_events(x, bpd, float(k), int(pw["median_days"]), L, stride, first_eval)
            near_ev = near_scheduled_event(ev["bar"].to_numpy(), sched, near_bars)          # per event, in `ev` order
            n_dgp = int((any_panel.events["kind"] == "up").sum())
            counts.append({"k_mult": float(k), "seed": seed, "n_up_events": len(ev), "years": years,
                           "per_year": len(ev) / years, "n_dgp_bursts": n_dgp, "n_near_events": int(near_ev.sum())})
            for i, r in enumerate(ev.itertuples(index=False)):
                ev_rows.append({"k_mult": float(k), "seed": seed, "bar": int(r.bar), "ratio": float(r.ratio),
                                "near": bool(near_ev[i])})
            for (H, lv), (fe_o, fe_r, alpha, K) in runs.items():
                d = per_event_differences(fe_o, fe_r, ev, L, alpha)
                for r in d.itertuples(index=False):
                    diffs.append({"k_mult": float(k), "horizon": H, "K": K, "level": lv, "seed": seed,
                                  "event": int(r.event), "bar": int(r.bar), "excess_ours": float(r.excess_ours),
                                  "excess_ref": float(r.excess_ref), "d": float(r.d),
                                  "near": bool(near_ev[int(r.event)])})
        print(f"  seed {seed}: " + ", ".join(f"k={c['k_mult']:g}: {c['n_up_events']} up events / {years:.1f} y"
                                             for c in counts if c["seed"] == seed), flush=True)
    return counts, diffs, pd.DataFrame(ev_rows), profiling


# ------------------------------------------------------------------------ validation-forecast mode
def fc_mode(fc_path: Path, x_path: Path, ours_q: str, ref_q: str, cfg: dict) -> tuple[list[dict], list[dict], pd.DataFrame]:
    """Validation-data mode (implemented, not run): same statistics from a per-forecast parquet and a bar series."""
    pw, mcfg = cfg["power"], cfg["metrics"]
    L, stride, bpd = int(mcfg["L"]), int(cfg["stride"]), int(cfg["sim"]["bars_per_day"])
    fc_path, x_path = refuse_sealed_path(fc_path), refuse_sealed_path(x_path)
    fc = pd.read_parquet(fc_path)
    xs = pd.read_parquet(x_path) if str(x_path).endswith(".parquet") else pd.read_csv(x_path)
    x = xs["x"].to_numpy(dtype=float)
    if "correction_c" in fc.columns and "correction" in fc.columns and not pd.api.types.is_numeric_dtype(fc["correction"]):
        fc = fc.rename(columns={"correction": "correction_rule", "correction_c": "correction"})
    ours, ref = fc.query(ours_q), fc.query(ref_q)
    if ours.empty or ref.empty:
        raise SystemExit("--ours / --ref selected no rows")
    counts, diffs, ev_rows = [], [], []
    first_eval = int(ours["issue_bar"].min())
    years = x.shape[0] / (365.0 * bpd)
    for k in pw["k_mult"]:
        ev = protocol_events(x, bpd, float(k), int(pw["median_days"]), L, stride, first_eval)
        counts.append({"k_mult": float(k), "seed": -1, "n_up_events": len(ev), "years": years,
                       "per_year": len(ev) / years, "n_dgp_bursts": -1})
        for r in ev.itertuples(index=False):
            ev_rows.append({"k_mult": float(k), "seed": -1, "bar": int(r.bar), "ratio": float(r.ratio)})
        for (H, lv), fo in ours.groupby(["horizon", "level"]):
            fr = ref[(ref["horizon"] == H) & (ref["level"] == lv)]
            if "in_eval" in fo.columns:
                fo, fr = fo[fo["in_eval"]], fr[fr["in_eval"]]
            fo, fr = fo.sort_values("issue_bar").reset_index(drop=True), fr.sort_values("issue_bar").reset_index(drop=True)
            d = per_event_differences(fo, fr, ev, L, 1.0 - float(lv))
            for r in d.itertuples(index=False):
                diffs.append({"k_mult": float(k), "horizon": int(H), "K": int(fo["K"].iloc[0]) if "K" in fo.columns else -1,
                              "level": float(lv), "seed": -1, "event": int(r.event), "bar": int(r.bar),
                              "excess_ours": float(r.excess_ours), "excess_ref": float(r.excess_ref), "d": float(r.d)})
    return counts, diffs, pd.DataFrame(ev_rows)


# ----------------------------------------------------------------------------------- x-only mode
def read_bars(path: str | os.PathLike, bar_minutes: float) -> dict[str, pd.DataFrame]:
    """{symbol: frame with close_time (UTC), x, missing, sorted by close_time} from a bars parquet. Requires
    BARS_COLUMNS (symbol optional: one series named 'ALL' without it) and a regular `bar_minutes` grid per
    symbol (missing bars must be present as missing = True rows, as scripts/build_dataset.py writes them)."""
    p = refuse_sealed_path(path)
    df = pd.read_parquet(p)
    lacking = [c for c in BARS_COLUMNS if c not in df.columns]
    if lacking:
        raise KeyError(f"{p}: bars file lacks column(s) {lacking}; need {BARS_COLUMNS} (+ optional symbol)")
    if "symbol" not in df.columns:
        df = df.assign(symbol="ALL")
    out: dict[str, pd.DataFrame] = {}
    for sym, g in df.groupby("symbol", sort=True):
        # The grid is defined by the bar's nominal slot (bar_id / open_time), not by close_time: exchange halts
        # leave early-closed bars whose close_time is shorter (docs/data_notes.md section 11), and those bars
        # are present, regular slots.
        grid_col = "bar_id" if "bar_id" in g.columns else ("open_time" if "open_time" in g.columns else "close_time")
        g = g.sort_values(grid_col, kind="stable").reset_index(drop=True)
        ct = pd.to_datetime(g["close_time"], utc=True)
        if len(g) > 1:
            if grid_col == "bar_id":
                step = np.diff(g["bar_id"].to_numpy(dtype=np.int64)).astype(float) * bar_minutes
            else:
                gt = pd.to_datetime(g[grid_col], utc=True)
                step = gt.diff().iloc[1:].dt.total_seconds().to_numpy(dtype=float) / 60.0
            if not np.allclose(step, bar_minutes):
                raise ValueError(f"{p}: symbol {sym}: bars are not on a regular {bar_minutes:g}-minute grid by {grid_col} "
                                 f"(steps from {step.min():g} to {step.max():g} min); missing bars must be present as missing=True rows")
        out[str(sym)] = pd.DataFrame({"close_time": ct, "x": g["x"].to_numpy(dtype=float),
                                      "missing": g["missing"].to_numpy(dtype=bool)})
    return out


def detector_warmup_bars(bars_per_day: int, median_days: int) -> int:
    """Bars before the first bar at which the protocol detector can fire: ratio[k] needs the 30-day median of
    the trailing-24h RV series ending one day earlier, and the crossing test needs ratio[k - 1]."""
    return (int(median_days) + 2) * int(bars_per_day) - 1


def detector_blind_mask(x, bars_per_day: int, median_days: int) -> np.ndarray:
    """Bars k whose ratio depends on a NaN bar: x[k - (median_days + 2) * bars_per_day + 2 .. k] has a NaN
    (the trailing 24h RV plus the 30-day median of the RV series ending one day earlier)."""
    span = (int(median_days) + 2) * int(bars_per_day) - 1
    nan = pd.Series(np.isnan(np.asarray(x, dtype=float)).astype(float))
    return nan.rolling(span, min_periods=1).max().to_numpy(dtype=float) > 0


def x_only_mode(x_path: str | os.PathLike, cfg: dict) -> tuple[list[dict], pd.DataFrame, dict[str, Any]]:
    """Protocol event counts on real bars (M3): per (k, symbol) counts, the event rows and run info."""
    pw, mcfg = cfg["power"], cfg["metrics"]
    L, stride, bpd = int(mcfg["L"]), int(cfg["stride"]), int(cfg["sim"]["bars_per_day"])
    md = int(pw["median_days"])
    t0 = time.perf_counter()
    series = read_bars(x_path, 1440.0 / bpd)
    warm = detector_warmup_bars(bpd, md)
    info: dict[str, Any] = {"x_path": str(x_path), "read_seconds": time.perf_counter() - t0, "bars_per_day": bpd,
                            "bar_minutes": 1440.0 / bpd, "median_days": md, "min_separation_bars": L * stride,
                            "detector_warmup_bars": warm, "detector_warmup_days": warm / bpd, "symbols": {},
                            "detector_seconds": []}
    counts, ev_rows = [], []
    for sym, g in series.items():
        x = g["x"].to_numpy(dtype=float)
        n = int(x.shape[0])
        blind = detector_blind_mask(x, bpd, md)
        eff_bars = max(n - warm, 0)
        eff_years = eff_bars / (365.0 * bpd)
        info["symbols"][sym] = {
            "n_bars": n, "years": n / (365.0 * bpd), "effective_years": eff_years,
            "close_time_first": g["close_time"].iloc[0].isoformat(), "close_time_last": g["close_time"].iloc[-1].isoformat(),
            "n_missing": int(g["missing"].sum()), "n_x_nan": int(np.isnan(x).sum()),
            "frac_detector_blind_after_warmup": float(blind[warm:].mean()) if eff_bars > 0 else float("nan")}
        for k in pw["k_mult"]:
            t1 = time.perf_counter()
            ev = M.shift_events(x, bpd, float(k), median_days=md, min_separation=L * stride)
            info["detector_seconds"].append({"symbol": sym, "k_mult": float(k), "seconds": time.perf_counter() - t1})
            up = ev[ev["kind"] == "up"]
            n_up, n_down = len(up), int((ev["kind"] == "down").sum())
            n_full = int((up["bar"].to_numpy() + L * stride <= n).sum())
            counts.append({"k_mult": float(k), "symbol": sym, "n_up_events": n_up, "n_up_events_full_window": n_full,
                           "n_down_events": n_down, "years": n / (365.0 * bpd), "effective_years": eff_years,
                           "per_year": n_up / eff_years if eff_years > 0 else float("nan")})
            for r in ev.itertuples(index=False):
                ev_rows.append({"k_mult": float(k), "symbol": sym, "kind": str(r.kind), "bar": int(r.bar),
                                "close_time": g["close_time"].iloc[int(r.bar)].isoformat(), "ratio": float(r.ratio),
                                "rv": float(r.rv), "ref": float(r.ref)})
        print(f"  {sym}: {n} bars ({n / (365.0 * bpd):.2f} y; {info['symbols'][sym]['n_x_nan']} NaN bars, detector blind on "
              f"{100 * info['symbols'][sym]['frac_detector_blind_after_warmup']:.1f}% of the bars after warm-up): "
              + ", ".join(f"k={c['k_mult']:g}: {c['n_up_events']} up / {c['n_down_events']} down"
                          for c in counts if c["symbol"] == sym), flush=True)
    events = pd.DataFrame(ev_rows, columns=["k_mult", "symbol", "kind", "bar", "close_time", "ratio", "rv", "ref"])
    return counts, events, info


def x_only_report(counts: list[dict], info: dict[str, Any], cfg: dict, sigma_from: dict | None = None) -> dict[str, Any]:
    """power.json of the x-only mode: pooled and per-symbol counts per k, MDD per unit sigma_d, and (with a
    simulation run's power.json) the MDD at the validation count using the simulated sigma_d."""
    pw = cfg["power"]
    alpha_h, power = _alpha_power(cfg)
    out: dict[str, Any] = {
        "mode": "x_only", "event_count_source": "validation_bars", "sigma_d_source": None, "x_path": info["x_path"],
        "alpha_family": float(pw["alpha_family"]), "n_tests": int(pw["n_tests"]), "alpha_holm_first_step": alpha_h,
        "power": power, "primary_sidedness": PRIMARY_SIDEDNESS,
        "z_sum": {"one_sided": z_sum(alpha_h, power, False), "two_sided": z_sum(alpha_h, power, True)},
        "L": int(cfg["metrics"]["L"]), "k_mult": [float(k) for k in pw["k_mult"]], "median_days": int(pw["median_days"]),
        "min_separation_bars": info["min_separation_bars"], "detector_warmup_bars": info["detector_warmup_bars"],
        "detector_warmup_days": info["detector_warmup_days"], "min_events_for_ci": MIN_EVENTS_FOR_CI,
        "symbols": info["symbols"], "events": {}, "cells": []}
    cdf = pd.DataFrame(counts)
    for k, g in cdf.groupby("k_mult"):
        n_pooled = int(g["n_up_events"].sum())
        eff = float(g["effective_years"].sum())
        out["events"][f"k={k:g}"] = {
            "n_up_events_pooled": n_pooled, "n_up_events_full_window_pooled": int(g["n_up_events_full_window"].sum()),
            "n_down_events_pooled": int(g["n_down_events"].sum()),
            "per_symbol": {str(r.symbol): {"n_up_events": int(r.n_up_events), "n_up_events_full_window": int(r.n_up_events_full_window),
                                           "n_down_events": int(r.n_down_events), "effective_years": float(r.effective_years),
                                           "per_year": float(r.per_year)} for r in g.itertuples(index=False)},
            "effective_years_pooled": eff, "per_year_pooled": n_pooled / eff if eff > 0 else float("nan"),
            "ci_suppressed": n_pooled < MIN_EVENTS_FOR_CI, "mdd_over_sigma_d": mdd_per_sigma(n_pooled, alpha_h, power)}
    if sigma_from:
        out["sigma_d_source"] = f"simulation:{sigma_from.get('run_id', '?')}"
        for c in sigma_from.get("cells", []):
            key = f"k={float(c['k_mult']):g}"
            if key not in out["events"]:
                continue
            n = out["events"][key]["n_up_events_pooled"]
            sd = float(c["sigma_d"])
            out["cells"].append({"k_mult": float(c["k_mult"]), "horizon": int(c["horizon"]), "K": int(c["K"]),
                                 "level": float(c["level"]), "sigma_d": sd, "sigma_d_source": out["sigma_d_source"],
                                 "mean_d_simulated": float(c.get("mean_d", float("nan"))), "n_events": n,
                                 "mdd_at_n_validation": mdd_both(sd, n, alpha_h, power)})
    return out


# ------------------------------------------------------------------------------- report (sim / fc)
def stratified_d(d, near) -> dict[str, float | int]:
    """mean_d / sigma_d (ddof = 1) / n of the per-event differences `d` among events flagged `near` a scheduled DGP
    up / jump event and among the rest ('calm'); NaN where a stratum has < 1 (mean) or < 2 (sigma_d) events."""
    d, near = np.asarray(d, dtype=float), np.asarray(near, dtype=bool)
    out: dict[str, float | int] = {}
    for tag, sel in (("near", near), ("calm", ~near)):
        v = d[sel]
        out[f"mean_d_{tag}"] = float(v.mean()) if v.size else float("nan")
        out[f"sigma_d_{tag}"] = float(v.std(ddof=1)) if v.size > 1 else float("nan")
        out[f"n_{tag}"] = int(v.size)
    return out


def power_report(counts: list[dict], diffs: list[dict], cfg: dict) -> dict[str, Any]:
    pw = cfg["power"]
    alpha_h, power = _alpha_power(cfg)
    cdf, ddf = pd.DataFrame(counts), pd.DataFrame(diffs)
    out: dict[str, Any] = {"alpha_family": float(pw["alpha_family"]), "n_tests": int(pw["n_tests"]),
                           "alpha_holm_first_step": alpha_h, "power": power, "primary_sidedness": PRIMARY_SIDEDNESS,
                           "z_sum": {"one_sided": z_sum(alpha_h, power, False), "two_sided": z_sum(alpha_h, power, True)},
                           "L": int(cfg["metrics"]["L"]), "ours": _ours_spec(cfg).label,
                           "reference": _ours_spec(cfg).reference().label,
                           "event_count_source": "dgp_calendar (diagnostic only, methods review M3; use --x for the validation count)",
                           "sigma_d_source": "simulation", "min_events_for_ci": MIN_EVENTS_FOR_CI,
                           "events_per_2y": {}, "cells": []}
    for k, g in cdf.groupby("k_mult"):
        out["events_per_2y"][f"k={k:g}"] = {"mean_per_2y": float(2.0 * g["per_year"].mean()), "mean_per_year": float(g["per_year"].mean()),
                                            "per_seed": [int(v) for v in g["n_up_events"]], "years_per_seed": float(g["years"].iloc[0]),
                                            "n_seeds": len(g), "dgp_bursts_per_seed": [int(v) for v in g["n_dgp_bursts"]]}
    if len(ddf):
        for (k, H, lv), g in ddf.groupby(["k_mult", "horizon", "level"]):
            n_seeds = int(g["seed"].nunique())
            n_per_2y = out["events_per_2y"][f"k={k:g}"]["mean_per_2y"]
            n_2y = max(round(n_per_2y), 2)
            sd = float(g["d"].std(ddof=1)) if len(g) > 1 else float("nan")
            cell = {"k_mult": float(k), "horizon": int(H), "K": int(g["K"].iloc[0]), "level": float(lv), "n_events_total": len(g),
                    "n_seeds": n_seeds, "mean_d": float(g["d"].mean()), "sigma_d": sd, "sigma_d_source": "simulation",
                    "mean_excess_ours": float(g["excess_ours"].mean()), "mean_excess_ref": float(g["excess_ref"].mean()),
                    "n_events_per_2y": n_per_2y, "mdd_at_n_per_2y": mdd_both(sd, n_2y, alpha_h, power),
                    "mdd_at_n_total": mdd_both(sd, len(g), alpha_h, power),
                    "mdd_over_sigma_d": mdd_per_sigma(n_2y, alpha_h, power)}
            if "near" in g.columns:                    # simulation only: strata of the SAME differences, pooled values above unchanged
                cell.update(stratified_d(g["d"].to_numpy(dtype=float), g["near"].to_numpy(dtype=bool)))
            out["cells"].append(cell)
    if len(ddf) and "near" in ddf.columns:
        out["strata"] = {"near_days": float(pw.get("near_days", NEAR_DAYS)),
                         "definition": "near = the event's bar lies within near_days after the start of a scheduled DGP up / jump "
                                       "event; calm = every other event. Descriptive split of the pooled differences (pooled "
                                       "mean_d / sigma_d stay primary)."}
    return out


def profiling_summary(profiling: list[dict], elapsed: float) -> dict[str, Any]:
    """m11: seconds per calibrator run and per panel for meta.json (simulation mode)."""
    if not profiling:
        return {"n_panels": 0, "elapsed_seconds": float(elapsed), "per_panel": []}
    runs = int(sum(int(p["n_runs"]) for p in profiling))
    calib = float(sum(float(p["calibrator_seconds_ours"]) + float(p["calibrator_seconds_ref"]) for p in profiling))
    return {"n_panels": len(profiling), "calibrator_runs": runs, "calibrator_seconds_total": calib,
            "calibrator_seconds_per_run_mean": calib / max(runs, 1),
            "calibrator_seconds_per_run_max": float(max(max(p["calibrator_seconds_ours"], p["calibrator_seconds_ref"]) for p in profiling)),
            "panel_build_seconds_mean": float(np.mean([float(p["build_seconds"]) for p in profiling])),
            "elapsed_seconds": float(elapsed), "per_panel": list(profiling),
            "definition": "calibrator seconds = evf.sim_runner.RunResult.seconds (run_series + forecast_table) of ours and "
                          "of the delayed/none reference; panel build seconds = evf.sim_runner.build_panel (simulate + oracle + bases)"}


def _mdd_text(m: dict[str, Any]) -> str:
    return (f"one-sided (PRIMARY) {m['one_sided']['normal']:.2f} normal / {m['one_sided']['t']:.2f} t; "
            f"two-sided {m['two_sided']['normal']:.2f} / {m['two_sided']['t']:.2f}")


# ------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "sim_study.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fc", type=Path, default=None, help="per-forecast parquet (validation-forecast mode; not run in Phase 2)")
    ap.add_argument("--x", type=Path, default=None,
                    help="bars parquet (close_time, x, missing[, symbol]); alone: x-only event counts; with --fc: the bar series")
    ap.add_argument("--ours", type=str, default=None, help="pandas query selecting our method in --fc")
    ap.add_argument("--ref", type=str, default=None, help="pandas query selecting the reference method in --fc")
    ap.add_argument("--sigma-from", type=Path, default=None,
                    help="x-only mode: power.json of a simulation run whose sigma_d is combined with the validation count")
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    for p in (args.fc, args.x):                      # refuse sealed paths before anything is written
        if p is not None:
            refuse_sealed_path(p)
    cfg = R.load_study_config(args.config, quick=args.quick)
    pw = cfg["power"]
    seeds = [args.seed + i for i in range(int(pw["n_seeds"]))]
    mode = "validation_forecasts" if args.fc is not None else ("x_only" if args.x is not None else "simulation")
    prefix = {"validation_forecasts": "power_fc", "x_only": "power_xonly", "simulation": "power"}[mode]
    run_dir = R.make_run_dir(args.out, prefix, args.seed, args.quick)
    meta = R.base_meta(ROOT, run_dir, args.seed, cfg, sys.argv)
    meta["mode"] = mode
    diffs: list[dict] = []
    if mode == "validation_forecasts":
        if args.x is None or not args.ours or not args.ref:
            raise SystemExit("--fc mode needs --x, --ours and --ref")
        print(f"run_dir={run_dir}\nmode=validation_forecasts fc={args.fc}", flush=True)
        counts, diffs, events = fc_mode(args.fc, args.x, args.ours, args.ref, cfg)
        report = power_report(counts, diffs, cfg)
        report.update({"mode": mode, "event_count_source": "validation_bars", "sigma_d_source": "validation_forecasts"})
        meta.update({"fc_path": str(args.fc), "x_path": str(args.x), "x_sha256": file_sha256(args.x),
                     "profiling": {"n_panels": 0, "elapsed_seconds": time.perf_counter() - t_start}})
    elif mode == "x_only":
        print(f"run_dir={run_dir}\nmode=x_only x={args.x} k={pw['k_mult']} median_days={pw['median_days']} "
              f"min_separation={int(cfg['metrics']['L']) * int(cfg['stride'])} bars", flush=True)
        sigma_from = None
        if args.sigma_from is not None:
            sigma_from = json.loads(Path(args.sigma_from).read_text())
            sigma_from.setdefault("run_id", Path(args.sigma_from).resolve().parent.name)
        counts, events, info = x_only_mode(args.x, cfg)
        report = x_only_report(counts, info, cfg, sigma_from)
        meta.update({"x_path": str(args.x), "x_bytes": int(Path(args.x).stat().st_size), "x_sha256": file_sha256(args.x),
                     "sigma_from": None if args.sigma_from is None else str(args.sigma_from),
                     "profiling": {"n_panels": 0, "read_seconds": info["read_seconds"],
                                   "detector_seconds": info["detector_seconds"],
                                   "detector_seconds_mean": float(np.mean([d["seconds"] for d in info["detector_seconds"]])),
                                   "elapsed_seconds": time.perf_counter() - t_start,
                                   "definition": "x-only mode runs no calibrator; detector seconds = evf.metrics.shift_events per (symbol, k)"}})
    else:
        print(f"run_dir={run_dir}\nmode=simulation DGP={pw['dgp']} base={pw['base']} n_days={pw['n_days']} seeds={seeds} "
              f"horizons={pw['horizons']} k={pw['k_mult']}", flush=True)
        counts, diffs, events, profiling = simulate_mode(cfg, seeds)
        report = power_report(counts, diffs, cfg)
        report["mode"] = mode
        meta["profiling"] = profiling_summary(profiling, time.perf_counter() - t_start)
    report["seeds"] = seeds
    report["run_id"] = run_dir.name
    (run_dir / "power.json").write_text(json.dumps(R._jsonable(report), indent=2))
    if mode != "x_only":
        pd.DataFrame(diffs).to_csv(run_dir / "per_event.csv", index=False)
    events.to_csv(run_dir / "events.csv", index=False)
    meta["elapsed_seconds"] = time.perf_counter() - t_start
    R.write_meta(run_dir, meta)
    print(json.dumps(R._jsonable(report), indent=2))
    print("\n=== summary ===")
    print(f"MDD primary = ONE-SIDED (H1 is directional: fewer excess misses; protocol item 4); two-sided reported alongside. "
          f"alpha_H = {report['alpha_holm_first_step']:.5f} (Holm first step over {report['n_tests']} tests), power {report['power']:.2f}.")
    if mode == "x_only":
        print(f"Event counts from validation bars ({args.x}); sigma_d is NOT estimated in this mode"
              + (f" -- taken from {report['sigma_d_source']}" if report["sigma_d_source"] else
                 " (pass --sigma-from <simulation power.json> for an MDD in misses/event)") + ".")
        print(f"Detector warm-up: {report['detector_warmup_days']:.1f} days per series (no event can fire earlier).")
        for key, e in report["events"].items():
            per_sym = ", ".join(f"{s} {v['n_up_events']}" for s, v in e["per_symbol"].items())
            m = e["mdd_over_sigma_d"]
            print(f"{key}: {e['n_up_events_pooled']} up events pooled ({per_sym}) in {e['effective_years_pooled']:.2f} effective "
                  f"years ({e['per_year_pooled']:.1f}/y); {e['n_up_events_full_window_pooled']} with a full L-origin post-window; "
                  f"{e['n_down_events_pooled']} down; CI suppressed: {e['ci_suppressed']}; MDD / sigma_d at n={e['n_up_events_pooled']}: "
                  f"one-sided (PRIMARY) {m['one_sided']:.3f}, two-sided {m['two_sided']:.3f}")
        for c in report["cells"]:
            print(f"k={c['k_mult']:g} H={c['horizon']} (K={c['K']}) level={c['level']:.2f}: sigma_d={c['sigma_d']:.2f} "
                  f"({c['sigma_d_source']}) -> MDD at n={c['n_events']} validation events: {_mdd_text(c['mdd_at_n_validation'])} misses/event")
    else:
        if mode == "simulation":
            print("Event counts below come from the DGP burst calendar (diagnostic, M3); the validation count needs --x bars_val.parquet.")
        for k, v in report["events_per_2y"].items():
            print(f"{k}: {v['mean_per_2y']:.1f} up events per 2 simulated years (per seed: {v['per_seed']}; DGP bursts: {v['dgp_bursts_per_seed']})")
        for c in report["cells"]:
            print(f"k={c['k_mult']:g} H={c['horizon']} (K={c['K']}) level={c['level']:.2f}: n={c['n_events_total']} events over "
                  f"{c['n_seeds']} seed(s), mean d={c['mean_d']:+.2f}, sigma_d={c['sigma_d']:.2f} misses/event ({c['sigma_d_source']}) -> "
                  f"MDD at n={c['n_events_per_2y']:.0f}/2y: {_mdd_text(c['mdd_at_n_per_2y'])} misses/event "
                  f"(= {c['mdd_over_sigma_d']['one_sided']:.2f} / {c['mdd_over_sigma_d']['two_sided']:.2f} sigma_d)")
            if "n_near" in c:
                print(f"    strata: near scheduled event n={c['n_near']} mean d={c['mean_d_near']:+.2f} sigma_d={c['sigma_d_near']:.2f}; "
                      f"calm n={c['n_calm']} mean d={c['mean_d_calm']:+.2f} sigma_d={c['sigma_d_calm']:.2f}")
        if "profiling" in meta and meta["profiling"].get("n_panels"):
            pr = meta["profiling"]
            print(f"profiling: {pr['calibrator_runs']} calibrator runs over {pr['n_panels']} panels: "
                  f"{pr['calibrator_seconds_per_run_mean']:.3f} s/run mean ({pr['calibrator_seconds_per_run_max']:.3f} max); "
                  f"panel build {pr['panel_build_seconds_mean']:.1f} s mean")
    print(f"wrote {run_dir} ({meta['elapsed_seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
