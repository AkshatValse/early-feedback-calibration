#!/usr/bin/env python
"""Sweep of candidate upward-shift definitions (ex-post, plus evaluation-only forward-looking labels) on simulated paths
with known truth, and event counts on the real validation bars.

Why: the protocol detector (evf.metrics.shift_events: trailing-24h RV / median of the trailing-24h RV series over
the 30 days ending one day before k, upward event at the first bar where the ratio crosses above k_mult, same-kind
events >= L x stride bars apart) fires mostly on heavy-tail noise on the step-up DGP, and H1 is tested per event,
so false triggers dilute the measured effect. This script scores alternatives where the truth is known.

Definitions swept (all share the 30-day median of the SAME-window RV series ending one day before k as the
denominator, and the same separation rule):
  k_mult      in {2, 3, 4}
  persistence in {1, 2, 3}   the protocol crossing bar c (ratio[c] > k_mult >= ratio[c - 1]) only counts when the
                             ratio is also above k_mult at the next persistence - 1 hourly origins (c + stride,
                             ..., c + (persistence - 1) x stride); the event is DECLARED at the last of these
                             bars (online-causal: it is the moment the persistence is confirmed). persistence 1
                             is the current rule exactly (the 24h variant is cross-checked against
                             evf.metrics.shift_events on every series).
  rv window   in {6h, 24h}   numerator = trailing-window RV; the reference keeps the one-day gap of the protocol.
The first (median_days + 2) x bars_per_day - 1 bars of every series are the common detector warm-up for all
variants (no event can fire there; the same bars are excluded from the events-per-year denominator).

Forward-looking variants (evaluation-only: the label uses bars AFTER the origin, so it is admissible only for labelling
regimes offline, identically for every method). At bar k, ratio_fwd[k] = RV over bars (k, k + F] divided by ref[k], the
median of the trailing-window RV series over the 30 days ending one day before k. An upward event is a bar with
ratio_fwd[k] > k_mult AND the protocol's trailing-24h ratio at k <= k_mult (the burst has not shown up in the trailing
window yet); same-kind events closer than L x stride bars are dropped, keeping the earliest. Windows:
  fwd6h        F = 6h,  ref = median of the trailing-6h RV series (scale-matched: calm ratio_fwd ~ 1; PRIMARY reading)
  fwd24h       F = 24h, ref = median of the trailing-24h RV series (the protocol reference)
  fwd6h_ref24  F = 6h,  ref = median of the trailing-24h RV series, literally as worded in the request; the calm ratio_fwd is
               then ~ 1/4, i.e. k_mult is a 4 k_mult rate multiple (sensitivity only)

Scoring against the DGP calendar (evf.sim events of type up / jump / spike; 'down' events are not scheduled
shocks). With W = WINDOW_DAYS x bars_per_day bars and F = 0 for the ex-post variants, F = the forward window for the
forward variants (an origin d sees bars (d, d + F], so it can legitimately precede the start by up to F):
  precision  = fraction of declared events d with -F <= d - s <= W for some scheduled start s
               (NaN if nothing is declared; on 'none' / 'heavy' there is nothing scheduled, so every declared event
               is a false trigger and precision is 0 whenever one is declared)
  recall     = fraction of scheduled events with s >= warm-up that have >= 1 declared event in [s - F, s + W]
  lag        = (first declared event in [s - F, s + W]) - s, in hours (negative = declared before the start), over the
               detected scheduled events: per seed p10 / median / p90 (and pooled over seeds in summary.csv / lags.csv)
  window hit rate = fraction of declared events whose post-window (the next L origins = [d, d + L x stride) bars, the
               window H1 measures) contains at least one scheduled start. By construction ~0 for an ex-post event that
               fires after the onset; `window_overlap_rate` (summary.csv only) is the fraction whose post-window overlaps
               a scheduled burst [start, end].
  events/yr  = declared events / effective years (series length minus warm-up, in years)
Real validation bars have no truth: only the events per effective year (pooled over symbols) are reported.

Outputs under --out/<run_id>/: sweep.csv (one row per definition x DGP x seed), lags.csv (one row per detected
scheduled event), validation.csv (definition x symbol), summary.csv (mean / min / max over seeds, pooled lag quantiles),
sweep.md (the tables), meta.json. Full runs also write
docs/event_definition_sweep.md (never overwritten without --overwrite-docs).

Usage:
    .venv/bin/python scripts/event_definition_sweep.py --seed 0 --out results [--quick]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import power_estimate as PE

import evf.metrics as M
import evf.sim as S
import evf.sim_runner as R

K_MULTS = (2.0, 3.0, 4.0)
PERSISTENCES = (1, 2, 3)
RV_HOURS = (6, 24)
DGPS = ("step_up", "step_up_hp", "none", "heavy", "jumps")
SCHEDULED_TYPES = ("up", "jump", "spike")
WINDOW_DAYS = 4.0                     # a declared event is 'true' if it lies within this many days after a scheduled start
QUICK_DAYS, QUICK_SEEDS = 120, 1
MIN_PRECISION, MIN_VAL_PER_YEAR = 0.7, 15.0
DEFAULT_BARS = ROOT / "data" / "processed" / "bars_val.parquet"
DEFAULT_DOCS = ROOT / "docs" / "event_definition_sweep.md"
SIM_METRICS = ("events_per_year", "precision", "recall", "lag_p10_h", "lag_median_h", "lag_p90_h", "window_hit_rate",
               "window_overlap_rate")
FWD_WINDOWS = ((6, None), (24, None), (6, 24))      # (forward window hours, reference-series window hours; None = same)
FWD_MIN_PRECISION, FWD_MIN_VAL_PER_YEAR, LAG_NEAR_ZERO_H = 0.8, 20.0, 2.0


# ------------------------------------------------------------------------------------- definitions
@dataclass(frozen=True)
class Definition:
    k_mult: float
    persistence: int
    rv_hours: int                        # ex-post: trailing numerator window; fwd: forward window F
    kind: str = "expost"                 # 'expost' | 'fwd' (forward-looking, evaluation-only)
    ref_hours: int | None = None         # fwd only: window of the reference RV series (default: rv_hours)

    def __post_init__(self) -> None:
        if self.kind not in ("expost", "fwd"):
            raise ValueError("kind must be 'expost' or 'fwd'")

    @property
    def name(self) -> str:
        if self.kind == "fwd":
            ref = "" if self.ref_hours in (None, self.rv_hours) else f"_ref{self.ref_hours}"
            return f"fwd{self.rv_hours}h{ref}_k{self.k_mult:g}"
        return f"k{self.k_mult:g}_p{self.persistence}_rv{self.rv_hours}h"

    @property
    def window_label(self) -> str:
        if self.kind == "fwd":
            return f"fwd {self.rv_hours}h" + ("" if self.ref_hours in (None, self.rv_hours) else f" ({self.ref_hours}h ref)")
        return f"{self.rv_hours}h"

    @property
    def persistence_label(self) -> str:
        return "-" if self.kind == "fwd" else str(self.persistence)

    @staticmethod
    def _hours_to_bars(hours: int, bars_per_day: int) -> int:
        bars, rem = divmod(hours * int(bars_per_day), 24)
        if rem or bars < 1:
            raise ValueError(f"{hours}h is not a whole number of bars at {bars_per_day} bars/day")
        return bars

    def rv_bars(self, bars_per_day: int) -> int:
        return self._hours_to_bars(self.rv_hours, bars_per_day)

    def ref_bars(self, bars_per_day: int) -> int:
        return self._hours_to_bars(self.ref_hours or self.rv_hours, bars_per_day)

    def back_bars(self, bars_per_day: int) -> int:
        """How far before a scheduled start a declared event can still be 'true': the forward window F (0 ex-post)."""
        return self.rv_bars(bars_per_day) if self.kind == "fwd" else 0

    def ratio_keys(self, bars_per_day: int) -> tuple[tuple, ...]:
        """Keys (see _ratios_for) of the ratio series this definition reads."""
        if self.kind == "fwd":
            return (("fwd", self.rv_bars(bars_per_day), self.ref_bars(bars_per_day)), ("trail", int(bars_per_day)))
        return (("trail", self.rv_bars(bars_per_day)),)

    @property
    def is_current_rule(self) -> bool:
        return self.kind == "expost" and self.persistence == 1 and self.rv_hours == 24


def all_definitions(k_mults: Sequence[float] = K_MULTS, persistences: Sequence[int] = PERSISTENCES,
                    rv_hours: Sequence[int] = RV_HOURS) -> list[Definition]:
    """The ex-post grid (k_mult x persistence x trailing window)."""
    return [Definition(float(k), int(p), int(h)) for h in rv_hours for k in k_mults for p in persistences]


def forward_definitions(k_mults: Sequence[float] = K_MULTS, windows=FWD_WINDOWS) -> list[Definition]:
    """The evaluation-only forward-looking variants (persistence is not used)."""
    return [Definition(float(k), 1, int(h), "fwd", None if ref is None else int(ref)) for h, ref in windows for k in k_mults]


def sweep_definitions() -> list[Definition]:
    return all_definitions() + forward_definitions()


# ----------------------------------------------------------------------------------------- detector
def common_start(bars_per_day: int, median_days: int) -> int:
    """First index at which the 24h-window ratio is non-NaN on a gap-free series; ratio values before it are
    masked to NaN for every variant so all variants share one evaluation region (the protocol warm-up)."""
    return PE.detector_warmup_bars(bars_per_day, median_days) - 1


def ratio_series(x, rv_bars: int, bars_per_day: int, median_days: int = 30, gap_bars: int | None = None,
                 start: int = 0) -> np.ndarray:
    """rv / ref with rv = trailing `rv_bars` sum (NaN if any bar is NaN) and ref = median of the rv series over
    the `median_days` days ending `gap_bars` (default one day) before k. For rv_bars == bars_per_day this is the
    ratio inside evf.metrics.shift_events, line for line. Entries before `start` are set to NaN."""
    bpd = int(bars_per_day)
    gap = bpd if gap_bars is None else int(gap_bars)
    rv = pd.Series(np.asarray(x, dtype=float)).rolling(int(rv_bars), min_periods=int(rv_bars)).sum()
    ref = rv.shift(gap).rolling(median_days * bpd, min_periods=median_days * bpd).median()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.array((rv / ref).to_numpy(dtype=float))     # writable copy
    ratio[:max(int(start), 0)] = np.nan
    return ratio


def persistent_up_events(ratio, k_mult: float, persistence: int, stride: int, min_separation: int) -> np.ndarray:
    """Declared upward-event bars. Candidates are the protocol crossing bars c (ratio[c] > k_mult >= ratio[c-1],
    both non-NaN) at which the ratio is also > k_mult at c + j x stride for j = 1..persistence-1; the event is
    declared at c + (persistence - 1) x stride. Successive declared bars closer than `min_separation` are dropped
    greedily (as in shift_events). persistence = 1 reproduces shift_events' 'up' events."""
    if persistence < 1 or stride < 1:
        raise ValueError("persistence and stride must be >= 1")
    r = np.asarray(ratio, dtype=float)
    n = r.shape[0]
    prev = np.roll(r, 1)
    prev[0] = np.nan
    ok = ~np.isnan(r) & ~np.isnan(prev) & (r > k_mult) & (prev <= k_mult)
    above = ~np.isnan(r) & (r > k_mult)
    for j in range(1, persistence):
        off = j * stride
        later = np.zeros(n, dtype=bool)
        if off < n:
            later[:n - off] = above[off:]
        ok &= later
    return thin_events(np.flatnonzero(ok) + (persistence - 1) * stride, min_separation)


def thin_events(bars, min_separation: int) -> np.ndarray:
    """Greedy separation (as in shift_events): keep the earliest bar, drop later ones closer than `min_separation`."""
    out: list[int] = []
    last = -np.inf
    for d in np.asarray(bars, dtype=np.int64):
        if d - last >= min_separation:
            out.append(int(d))
            last = d
    return np.asarray(out, dtype=np.int64)


def forward_ratio(x, fwd_bars: int, ref_bars: int, bars_per_day: int, median_days: int = 30, start: int = 0) -> np.ndarray:
    """EVALUATION-ONLY (looks ahead): RV over bars (k, k + fwd_bars] divided by ref[k], the median of the trailing
    `ref_bars` RV series over the `median_days` days ending one day before k (the shift_events reference when
    ref_bars == bars_per_day). NaN if the forward window has a NaN bar or runs past the series; entries before `start`
    are NaN."""
    bpd = int(bars_per_day)
    xs = pd.Series(np.asarray(x, dtype=float))
    ref = xs.rolling(int(ref_bars), min_periods=int(ref_bars)).sum().shift(bpd).rolling(
        median_days * bpd, min_periods=median_days * bpd).median()
    fwd = xs.rolling(int(fwd_bars), min_periods=int(fwd_bars)).sum().shift(-int(fwd_bars))   # sum of x[k+1 .. k+fwd_bars]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.array((fwd / ref).to_numpy(dtype=float))
    ratio[:max(int(start), 0)] = np.nan
    return ratio


def forward_up_events(ratio_fwd, ratio_trail, k_mult: float, min_separation: int) -> np.ndarray:
    """EVALUATION-ONLY upward events: bars with ratio_fwd > k_mult AND the trailing ratio <= k_mult (both non-NaN: the
    burst has not shown up in the trailing window yet), thinned to events >= `min_separation` bars apart, keeping the
    earliest."""
    f, t = np.asarray(ratio_fwd, dtype=float), np.asarray(ratio_trail, dtype=float)
    ok = ~np.isnan(f) & ~np.isnan(t) & (f > k_mult) & (t <= k_mult)
    return thin_events(np.flatnonzero(ok), min_separation)


def declared_bars(x, ratios: dict, d: Definition, *, bars_per_day: int, median_days: int, stride: int,
                  min_separation: int) -> np.ndarray:
    """Declared upward-event bars of definition `d`; `ratios` as returned by _ratios_for. The current rule (persistence 1,
    24h window) is taken from evf.metrics.shift_events and cross-checked against the local implementation; the other
    ex-post variants use persistent_up_events on the (masked) ratio of their window; the forward variants use
    forward_up_events."""
    bpd = int(bars_per_day)
    if d.kind == "fwd":
        return forward_up_events(ratios[d.ratio_keys(bpd)[0]], ratios[("trail", bpd)], d.k_mult, min_separation)
    local = persistent_up_events(ratios[d.ratio_keys(bpd)[0]], d.k_mult, d.persistence, stride, min_separation)
    if not d.is_current_rule:
        return local
    ev = M.shift_events(x, bars_per_day, d.k_mult, median_days=median_days, min_separation=min_separation)
    ref = ev.loc[ev["kind"] == "up", "bar"].to_numpy(dtype=np.int64)
    if not np.array_equal(ref, local):
        raise RuntimeError(f"{d.name}: local detector disagrees with evf.metrics.shift_events "
                           f"({local.size} vs {ref.size} events)")
    return ref


# ------------------------------------------------------------------------------------------ scoring
def score_events(declared, starts, evaluable_from: int, window_bars: int, bars_per_hour: float, back_bars: int = 0,
                ends=None, post_bars: int | None = None) -> dict:
    """Score declared event bars against scheduled start bars (see the module docstring). A declared event d is true if
    -back_bars <= d - s <= window_bars for some start s; `ends` (burst end bars, default = starts) and `post_bars` (the
    H1 post-window length in bars, default: not scored) give the window hit / overlap rates. The returned dict has a
    `detections` list of (start, lag in hours) for the detected scheduled events."""
    d = np.sort(np.asarray(declared, dtype=np.int64))
    s_all = np.asarray(starts, dtype=np.int64)
    order = np.argsort(s_all, kind="stable")
    s = s_all[order]
    e = s.copy() if ends is None else np.asarray(ends, dtype=np.int64)[order]
    n, m = d.size, s.size
    back, wb = int(back_bars), int(window_bars)
    if n and m:
        in_win = np.searchsorted(s, d + back, side="right") > np.searchsorted(s, d - wb, side="left")
        cnt = np.searchsorted(d, s + wb, side="right") - np.searchsorted(d, s - back, side="left")
        multi = int((cnt >= 2).sum())
    else:
        in_win, multi = np.zeros(n, dtype=bool), 0
    evaluable = s[s >= evaluable_from]
    detections: list[tuple[int, float]] = []
    for st in evaluable:
        j = int(np.searchsorted(d, st - back, side="left"))
        if j < n and d[j] <= st + wb:
            detections.append((int(st), (d[j] - st) / bars_per_hour))
    lags = [lag for _, lag in detections]
    hit = overlap = np.zeros(n, dtype=bool)
    if post_bars and n and m:
        a, b = np.searchsorted(s, d, side="left"), np.searchsorted(s, d + int(post_bars), side="left")
        hit = b > a
        idx = b - 1                                            # latest start inside or before the post-window
        overlap = (idx >= 0) & (e[np.maximum(idx, 0)] >= d)
    nan = float("nan")
    return {"n_events": int(n), "n_scheduled": int(m), "n_scheduled_evaluable": int(evaluable.size),
            "n_true": int(in_win.sum()), "precision": float(in_win.sum() / n) if n else nan,
            "n_detected": len(lags), "recall": len(lags) / evaluable.size if evaluable.size else nan,
            "lag_p10_h": float(np.percentile(lags, 10)) if lags else nan,
            "lag_median_h": float(np.median(lags)) if lags else nan,
            "lag_p90_h": float(np.percentile(lags, 90)) if lags else nan, "n_windows_multi": multi,
            "n_window_hit": int(hit.sum()), "window_hit_rate": float(hit.sum() / n) if n else nan,
            "n_window_overlap": int(overlap.sum()), "window_overlap_rate": float(overlap.sum() / n) if n else nan,
            "detections": detections}


# ----------------------------------------------------------------------------------------- the sweep
def _geometry(cfg: dict) -> dict:
    bpd, md = int(cfg["sim"]["bars_per_day"]), int(cfg["power"]["median_days"])
    stride, L = int(cfg["stride"]), int(cfg["metrics"]["L"])
    return {"bpd": bpd, "md": md, "stride": stride, "L": L, "sep": L * stride, "warm": PE.detector_warmup_bars(bpd, md),
            "start": common_start(bpd, md), "window_bars": round(WINDOW_DAYS * bpd), "bph": bpd / 24.0}


def _ratios_for(x: np.ndarray, defs: Sequence[Definition], g: dict) -> dict:
    """{('trail', rv_bars): trailing ratio, ('fwd', fwd_bars, ref_bars): forward ratio} for every series the definitions read."""
    out: dict = {}
    for d in defs:
        for key in d.ratio_keys(g["bpd"]):
            if key in out:
                continue
            if key[0] == "trail":
                out[key] = ratio_series(x, key[1], g["bpd"], g["md"], start=g["start"])
            else:
                out[key] = forward_ratio(x, key[1], key[2], g["bpd"], g["md"], start=g["start"])
    return out


def _def_cols(d: Definition) -> dict:
    return {"definition": d.name, "kind": d.kind, "k_mult": d.k_mult, "persistence": d.persistence, "rv_hours": d.rv_hours}


def sweep_path(x: np.ndarray, starts: np.ndarray, defs: Sequence[Definition], g: dict,
               ends: np.ndarray | None = None) -> tuple[list[dict], list[dict]]:
    """(rows, lag rows) for one path: one row per definition (`starts` = scheduled up / jump / spike start bars, `ends`
    their last bars) and one lag row per detected scheduled event."""
    n = int(x.shape[0])
    years_eff = max(n - g["warm"], 0) / (365.0 * g["bpd"])
    ratios = _ratios_for(x, defs, g)
    rows, lag_rows = [], []
    for d in defs:
        bars = declared_bars(x, ratios, d, bars_per_day=g["bpd"], median_days=g["md"], stride=g["stride"],
                             min_separation=g["sep"])
        sc = score_events(bars, starts, g["warm"], g["window_bars"], g["bph"], back_bars=d.back_bars(g["bpd"]),
                          ends=ends, post_bars=g["sep"])
        det = sc.pop("detections")
        rows.append({**_def_cols(d), "ref_hours": d.ref_hours or d.rv_hours, "rv_bars": d.rv_bars(g["bpd"]),
                     "back_bars": d.back_bars(g["bpd"]), "years_effective": years_eff,
                     "events_per_year": sc["n_events"] / years_eff if years_eff > 0 else float("nan"), **sc})
        lag_rows += [{"definition": d.name, "start_bar": st, "lag_h": lag} for st, lag in det]
    return rows, lag_rows


def simulate_rows(cfg: dict, dgps: Sequence[str], seeds: Sequence[int], n_days: int, defs: Sequence[Definition],
                  g: dict) -> tuple[list[dict], list[dict]]:
    rows, lag_rows = [], []
    for dgp in dgps:
        family, sim_cfg, reg_cfg = R.dgp_family(cfg, dgp), R.sim_cfg_for(cfg, dgp), R.regime_cfg_for(cfg, dgp)
        for seed in seeds:
            t0 = time.perf_counter()
            path = S.simulate_path(R.make_sim_config(family, int(seed), int(n_days), sim_cfg, reg_cfg))
            ev = path["events"]
            sched = ev[ev["type"].isin(SCHEDULED_TYPES)]
            starts, ends = sched["start_bar"].to_numpy(dtype=np.int64), sched["end_bar"].to_numpy(dtype=np.int64)
            r, lr = sweep_path(path["x"], starts, defs, g, ends)
            tag = {"dgp": dgp, "family": family, "seed": int(seed)}
            rows += [{**row, **tag, "n_days": int(n_days)} for row in r]
            lag_rows += [{**row, **tag} for row in lr]
            print(f"  {dgp} seed {seed}: {len(starts)} scheduled events, {time.perf_counter() - t0:.1f}s", flush=True)
    return rows, lag_rows


def validation_rows(bars_path: Path, defs: Sequence[Definition], g: dict) -> tuple[list[dict], dict]:
    """Declared-event counts of every definition on the real validation bars, per symbol."""
    bars_path = PE.refuse_sealed_path(bars_path)
    series = PE.read_bars(bars_path, 1440.0 / g["bpd"])
    rows, info = [], {"bars_path": str(bars_path), "bars_sha256": PE.file_sha256(bars_path), "symbols": {}}
    pooled_bars: dict[str, list[np.ndarray]] = {d.name: [] for d in defs}
    for sym, frame in series.items():
        x = frame["x"].to_numpy(dtype=float)
        n = int(x.shape[0])
        years_eff = max(n - g["warm"], 0) / (365.0 * g["bpd"])
        info["symbols"][sym] = {"n_bars": n, "n_x_nan": int(np.isnan(x).sum()), "years_effective": years_eff,
                                "close_time_first": frame["close_time"].iloc[0].isoformat(),
                                "close_time_last": frame["close_time"].iloc[-1].isoformat()}
        ratios = _ratios_for(x, defs, g)
        for d in defs:
            bars = declared_bars(x, ratios, d, bars_per_day=g["bpd"], median_days=g["md"], stride=g["stride"],
                                 min_separation=g["sep"])
            pooled_bars[d.name].append(bars)
            rows.append({**_def_cols(d), "symbol": sym, "n_bars": n, "years_effective": years_eff, "n_events": int(bars.size),
                         "events_per_year": bars.size / years_eff if years_eff > 0 else float("nan")})
        print(f"  {sym}: {n} bars, {info['symbols'][sym]['n_x_nan']} NaN, {years_eff:.3f} effective years", flush=True)
    info["clusters"] = {k: event_clusters(np.concatenate(v), g["sep"]) for k, v in pooled_bars.items()}
    return rows, info


def event_clusters(bars, max_gap: int) -> int:
    """Number of groups when the pooled event bars of all symbols (aligned by bar position on the shared grid) are sorted and
    split wherever the gap exceeds `max_gap` bars: a lower bound on the number of distinct market-level shifts, since
    BTC and ETH events of the same shift coincide."""
    b = np.sort(np.asarray(bars, dtype=np.int64))
    return int(1 + (np.diff(b) > max_gap).sum()) if b.size else 0


# --------------------------------------------------------------------------------------- aggregation
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k / n (NaN, NaN for n = 0)."""
    if n <= 0:
        return float("nan"), float("nan")
    p, den = k / n, 1.0 + z * z / n
    centre, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(centre - half, 0.0), min(centre + half, 1.0)


def _mmm(v) -> tuple[float, float, float, int]:
    a = np.asarray(v, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    return float(a.mean()), float(a.min()), float(a.max()), int(a.size)


def summarize(sim: pd.DataFrame, val: pd.DataFrame | None, clusters: dict[str, int] | None = None,
              lags: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean / min / max over seeds per (definition, DGP) for the simulated rows, plus pooled counts and pooled lag
    quantiles (over all detected scheduled events of all seeds; `lags` = the lag rows); the 'validation' pseudo-DGP
    carries the pooled events/yr in `events_per_year_mean` and the per-symbol min / max."""
    out = []
    keys = ["definition", "kind", "k_mult", "persistence", "rv_hours"]
    pooled_lags = {} if lags is None or not len(lags) else {k: v["lag_h"].to_numpy(dtype=float) for k, v in lags.groupby(["definition", "dgp"])}
    for (name, kind, k, p, h, dgp), gdf in sim.groupby(keys + ["dgp"], sort=False):
        row = {"definition": name, "kind": kind, "k_mult": k, "persistence": p, "rv_hours": h, "dgp": dgp, "n_seeds": len(gdf)}
        for m in SIM_METRICS:
            mean, lo, hi, nd = _mmm(gdf[m])
            row.update({f"{m}_mean": mean, f"{m}_min": lo, f"{m}_max": hi, f"{m}_n_defined": nd})
        for c in ("n_events", "n_true", "n_scheduled_evaluable", "n_detected", "n_windows_multi", "n_window_hit", "n_window_overlap"):
            row[f"{c}_total"] = int(gdf[c].sum())
        n_ev, n_tr = row["n_events_total"], row["n_true_total"]
        row["precision_pooled"] = n_tr / n_ev if n_ev else float("nan")        # all seeds' events pooled (denominators in n_*_total)
        row["precision_pooled_wilson_lo"], row["precision_pooled_wilson_hi"] = wilson(n_tr, n_ev)
        row["window_hit_rate_pooled"] = row["n_window_hit_total"] / n_ev if n_ev else float("nan")
        pl = pooled_lags.get((name, dgp))
        row["n_lags_pooled"] = 0 if pl is None else int(pl.size)
        for tag, q in (("p10", 10), ("median", 50), ("p90", 90)):
            row[f"lag_pooled_{tag}_h"] = float(np.percentile(pl, q)) if pl is not None and pl.size else float("nan")
        out.append(row)
    if val is not None and len(val):
        for (name, kind, k, p, h), gdf in val.groupby(keys, sort=False):
            eff = float(gdf["years_effective"].sum())
            n_ev = int(gdf["n_events"].sum())
            row = {"definition": name, "kind": kind, "k_mult": k, "persistence": p, "rv_hours": h, "dgp": "validation",
                   "n_seeds": len(gdf), "events_per_year_mean": n_ev / eff if eff > 0 else float("nan"),
                   "events_per_year_min": float(gdf["events_per_year"].min()),
                   "events_per_year_max": float(gdf["events_per_year"].max()),
                   "events_per_year_n_defined": len(gdf), "n_events_total": n_ev, "n_symbols": len(gdf),
                   "events_per_calendar_year": n_ev / (eff / len(gdf)) if eff > 0 else float("nan"),
                   "n_clusters_total": (clusters or {}).get(name, -1)}
            out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------- tables
def _fmt(mean: float, lo: float, hi: float, digits: int = 2) -> str:
    if mean is None or np.isnan(mean):
        return "n/a"
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _cell(summ: pd.DataFrame, name: str, dgp: str, metric: str, digits: int = 2) -> str:
    r = summ[(summ["definition"] == name) & (summ["dgp"] == dgp)]
    if r.empty or f"{metric}_mean" not in r.columns:
        return "n/a"
    r = r.iloc[0]
    return _fmt(r[f"{metric}_mean"], r[f"{metric}_min"], r[f"{metric}_max"], digits)


def _val_cell(summ: pd.DataFrame, name: str) -> str:
    r = summ[(summ["definition"] == name) & (summ["dgp"] == "validation")]
    if r.empty:
        return "n/a"
    r = r.iloc[0]
    nc = int(r["n_clusters_total"]) if "n_clusters_total" in r.index and r["n_clusters_total"] >= 0 else None
    return f"{r['events_per_year_mean']:.1f} (n={int(r['n_events_total'])}" + (f", {nc} clusters)" if nc is not None else ")")


def _row_val(summ: pd.DataFrame, name: str, dgp: str, col: str) -> float:
    r = summ[(summ["definition"] == name) & (summ["dgp"] == dgp)]
    return float(r.iloc[0][col]) if len(r) and col in r.columns else float("nan")


def qualifying(summ: pd.DataFrame, names: Sequence[str], min_precision: float = MIN_PRECISION,
               min_val: float = MIN_VAL_PER_YEAR, calendar_year: bool = False) -> dict[str, dict[str, bool]]:
    """Per definition: precision on step_up (mean over seeds / worst seed) >= min_precision and validation events/yr >=
    min_val, where the validation rate is per symbol-year (pooled events / summed effective symbol-years; the convention of
    power_estimate's per_year_pooled) or, with `calendar_year`, the pooled count per effective calendar year."""
    col = "events_per_calendar_year" if calendar_year else "events_per_year_mean"
    out = {}
    for n in names:
        pm, pmin = _row_val(summ, n, "step_up", "precision_mean"), _row_val(summ, n, "step_up", "precision_min")
        vv = _row_val(summ, n, "validation", col)
        out[n] = {"mean_ok": bool(pm >= min_precision and vv >= min_val), "worst_seed_ok": bool(pmin >= min_precision and vv >= min_val)}
    return out


def _md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def forward_criterion(summ: pd.DataFrame, defs: Sequence[Definition]) -> list[dict]:
    """Per forward-looking definition: seed-mean step_up precision >= FWD_MIN_PRECISION, validation events per symbol-year
    >= FWD_MIN_VAL_PER_YEAR and |pooled median lag| <= LAG_NEAR_ZERO_H."""
    rows = []
    for d in defs:
        if d.kind != "fwd":
            continue
        prec = _row_val(summ, d.name, "step_up", "precision_mean")
        val = _row_val(summ, d.name, "validation", "events_per_year_mean")
        med = _row_val(summ, d.name, "step_up", "lag_pooled_median_h")
        r = {"name": d.name, "label": f"{d.window_label}, k={d.k_mult:g}", "precision": prec, "precision_min": _row_val(summ, d.name, "step_up", "precision_min"),
             "recall": _row_val(summ, d.name, "step_up", "recall_mean"), "val": val, "lag_p10": _row_val(summ, d.name, "step_up", "lag_pooled_p10_h"),
             "lag_median": med, "lag_p90": _row_val(summ, d.name, "step_up", "lag_pooled_p90_h"),
             "ok_precision": bool(prec >= FWD_MIN_PRECISION), "ok_val": bool(val >= FWD_MIN_VAL_PER_YEAR), "ok_lag": bool(abs(med) <= LAG_NEAR_ZERO_H)}
        r["ok_all"] = r["ok_precision"] and r["ok_val"] and r["ok_lag"]
        rows.append(r)
    return rows


def _pooled_lag_cell(summ: pd.DataFrame, name: str, dgp: str) -> str:
    r = summ[(summ["definition"] == name) & (summ["dgp"] == dgp)]
    if r.empty or "lag_pooled_median_h" not in r.columns or np.isnan(r.iloc[0]["lag_pooled_median_h"]):
        return "n/a"
    r = r.iloc[0]
    return (f"{r['lag_pooled_p10_h']:.1f} / {r['lag_pooled_median_h']:.1f} / {r['lag_pooled_p90_h']:.1f} (n={int(r['n_lags_pooled'])})")


def tables_markdown(summ: pd.DataFrame, defs: Sequence[Definition], dgps: Sequence[str]) -> str:
    """Table A: step_up detail + validation events/yr; Table B: the other DGPs; Table C: pooled lag quantiles.
    Cells are mean [min, max] over seeds unless stated."""
    names = [d.name for d in defs]
    q_sym, q_cal = qualifying(summ, names), qualifying(summ, names, calendar_year=True)

    def flag(q: dict[str, bool]) -> str:
        return "all seeds" if q["worst_seed_ok"] else ("seed-mean" if q["mean_ok"] else "no")
    rows_a = []
    for d in defs:
        rows_a.append([f"{d.k_mult:g}", d.persistence_label, d.window_label,
                       _cell(summ, d.name, "step_up", "precision"), _cell(summ, d.name, "step_up", "recall"),
                       _cell(summ, d.name, "step_up", "window_hit_rate"),
                       _cell(summ, d.name, "step_up", "lag_p10_h", 1), _cell(summ, d.name, "step_up", "lag_median_h", 1),
                       _cell(summ, d.name, "step_up", "lag_p90_h", 1),
                       _cell(summ, d.name, "step_up", "events_per_year", 1), _val_cell(summ, d.name),
                       flag(q_sym[d.name]), flag(q_cal[d.name])])
    ta = _md_table(["k_mult", "persist.", "window", "precision", "recall", "window hit rate", "lag p10 (h)", "lag median (h)",
                    "lag p90 (h)", "sim events/yr", "validation events/yr (per symbol-yr)",
                    f"meets prec>={MIN_PRECISION:g} & val>={MIN_VAL_PER_YEAR:g}/symbol-yr",
                    f"meets prec>={MIN_PRECISION:g} & val>={MIN_VAL_PER_YEAR:g}/pooled cal-yr"], rows_a)
    others = [g for g in dgps if g != "step_up"]
    scheduled = [g for g in others if g in ("step_up_hp", "jumps")]
    header_b = ["k_mult", "persist.", "window"]
    for g in others:
        if g in scheduled:
            header_b += [f"{g} precision", f"{g} recall", f"{g} window hit rate", f"{g} lag med (h)"]
        else:
            header_b += [f"{g} events/yr"]
    header_b += ["validation events/yr (per symbol-yr)"]
    rows_b = []
    for d in defs:
        r = [f"{d.k_mult:g}", d.persistence_label, d.window_label]
        for g in others:
            if g in scheduled:
                r += [_cell(summ, d.name, g, "precision"), _cell(summ, d.name, g, "recall"),
                      _cell(summ, d.name, g, "window_hit_rate"), _cell(summ, d.name, g, "lag_median_h", 1)]
            else:
                r += [_cell(summ, d.name, g, "events_per_year", 1)]
        r += [_val_cell(summ, d.name)]
        rows_b.append(r)
    tb = _md_table(header_b, rows_b)
    sched_all = [g for g in dgps if g in ("step_up", "step_up_hp", "jumps")]
    rows_c = [[f"{d.k_mult:g}", d.persistence_label, d.window_label] + [_pooled_lag_cell(summ, d.name, g) for g in sched_all] for d in defs]
    tc = _md_table(["k_mult", "persist.", "window"] + [f"{g}: p10 / median / p90 (n)" for g in sched_all], rows_c)
    return ("### Table A. step_up DGP (scheduled bursts), per definition\n\n" + ta +
            "\n\n### Table B. Other DGPs (none / heavy: every declared event is a false trigger)\n\n" + tb +
            "\n\n### Table C. Detection lag in hours, pooled over seeds (negative = declared before the scheduled start)\n\n" + tc + "\n")


def build_markdown(summ: pd.DataFrame, defs: Sequence[Definition], dgps: Sequence[str], meta: dict) -> str:
    names = [d.name for d in defs]
    q_sym, q_cal = qualifying(summ, names), qualifying(summ, names, calendar_year=True)

    def names_of(q: dict, key: str) -> str:
        sel = [n for n, v in q.items() if v[key]]
        return ", ".join(f"`{n}`" for n in sel) if sel else "none"
    shown = [n for n in names if q_cal[n]["mean_ok"] or q_sym[n]["mean_ok"]]
    pooled_lines = []
    for n in shown:
        r = summ[(summ["definition"] == n) & (summ["dgp"] == "step_up")]
        v = summ[(summ["definition"] == n) & (summ["dgp"] == "validation")]
        if len(r) and len(v):
            r, v = r.iloc[0], v.iloc[0]
            pooled_lines.append(f"- `{n}`: pooled step_up precision {int(r['n_true_total'])}/{int(r['n_events_total'])} = {r['precision_pooled']:.2f} "
                                f"(Wilson 95% [{r['precision_pooled_wilson_lo']:.2f}, {r['precision_pooled_wilson_hi']:.2f}]); validation {int(v['n_events_total'])} pooled events "
                                f"= {v['events_per_year_mean']:.1f} per symbol-year = {v['events_per_calendar_year']:.1f} pooled per calendar year, "
                                f"{int(v['n_clusters_total'])} clusters")
    fc = forward_criterion(summ, defs)

    def yn(b: bool) -> str:
        return "yes" if b else "no"
    def num(v: float, digits: int = 2) -> str:
        return "n/a" if v is None or np.isnan(v) else f"{v:.{digits}f}"
    fwd_rows = [[f"`{r['name']}`", f"{num(r['precision'])} (worst seed {num(r['precision_min'])})", num(r["recall"]), num(r["val"], 1),
                 f"{num(r['lag_p10'], 1)} / {num(r['lag_median'], 1)} / {num(r['lag_p90'], 1)}", yn(r["ok_precision"]), yn(r["ok_val"]),
                 yn(r["ok_lag"]), yn(r["ok_all"])] for r in fc]
    fwd_table = _md_table(["definition", "step_up precision", "recall", "validation events/symbol-yr", "pooled lag p10 / med / p90 (h)",
                           f"prec>={FWD_MIN_PRECISION:g}", f"val>={FWD_MIN_VAL_PER_YEAR:g}/symbol-yr", f"|median lag|<={LAG_NEAR_ZERO_H:g}h", "all three"],
                          fwd_rows) if fwd_rows else "(no forward-looking definitions in this run)"
    head = f"""# Shift-definition sweep (ex-post and forward-looking evaluation labels)

Generated by `scripts/event_definition_sweep.py` (run `{meta['run_id']}`, seeds {meta['seeds']}, {meta['n_days']} simulated days per
seed and DGP, git `{str(meta['git_sha'])[:10]}`{' (dirty)' if meta.get('git_dirty') else ''}; validation bars `{meta['validation']['bars_path']}`).
Command: `{meta['command']}`

Cells are the mean over seeds with [min, max] over seeds in brackets. Validation column: pooled events / summed effective symbol-years
(the `per_year_pooled` convention of `power_estimate.py`, i.e. the mean rate per symbol-year), with the raw pooled count n and the number of
clusters (pooled BTC + ETH events chained within {meta['min_separation']} bars of each other, a lower bound on the number of distinct market-level shifts: the two
symbols' events largely coincide). The pooled count per effective calendar year is the rate times the number of symbols.

**Ex-post definitions.** k_mult x persistence x RV window; the denominator is always the 30-day median of the same-window RV series ending one day
before k. Persistence p: the protocol crossing bar c (ratio[c] > k_mult >= ratio[c-1]) counts only if the ratio is also above
k_mult at the next p-1 hourly origins (c + {meta['stride']}, ...); the event is declared at the last of them. p = 1 and 24h is the current rule.
Same-kind events closer than L x stride = {meta['min_separation']} bars are dropped greedily on the declared bars.

**Forward-looking definitions (evaluation-only; they look ahead, so they are admissible only to label regimes offline, identically for every method).**
At bar k, ratio_fwd = RV over bars (k, k+F] / ref[k], ref = median of the trailing-window RV series over the 30 days ending one day before k. An upward event is a bar with
ratio_fwd > k_mult and the trailing-24h protocol ratio at k <= k_mult (the burst is not in the trailing window yet), thinned to events >= {meta['min_separation']} bars apart keeping the earliest;
every 5-minute bar is a candidate. `fwd 6h` (F = 6h) uses the trailing-6h median as ref so that the calm ratio is about 1 (primary reading; the request's wording, a 24h-median ref,
leaves the calm ratio at about 1/4); `fwd 6h (24h ref)` is that literal reading, i.e. a k_mult that is four times as demanding in rate terms (sensitivity); `fwd 24h` (F = 24h) uses the protocol reference.
Persistence is not used (shown as `-`).

**Scoring window.** A declared event is *true* when -F <= d - s <= {WINDOW_DAYS:g} days ({meta['window_bars']} bars) for some scheduled DGP up / jump event start s (F = 0 for ex-post variants,
F = the forward window for forward ones: an origin sees bars (d, d+F]); recall is the fraction of scheduled events (starting after the {meta['warm']}-bar detector warm-up)
with at least one declared event in [s - F, s + {meta['window_bars']}]; lag = first declared event in that window minus the start, in hours (negative = before the start), over detected events
(Tables A/B: per-seed p10 / median / p90 averaged over seeds; Table C: pooled over seeds). events/yr use effective years (series length minus the warm-up).
**Window hit rate** = fraction of declared events whose post-window, the next L = {meta['L']} origins = [d, d + {meta['min_separation']}) bars (the window H1 measures), contains at least one scheduled DGP start;
for an ex-post event that fires after the onset it is about 0 by construction (`window_overlap_rate` in summary.csv is the fraction whose post-window overlaps a scheduled burst).
Two-event caveat: the separation ({meta['min_separation']} bars = 3 days) is shorter than the {WINDOW_DAYS:g}-day window, so one burst window can hold two declared events and both count as true.

{tables_markdown(summ, defs, dgps)}
**Criterion** (precision >= {MIN_PRECISION:g} on step_up and >= {MIN_VAL_PER_YEAR:g} validation events per year). Seed-mean precision, validation rate per symbol-year:
{names_of(q_sym, 'mean_ok')}; seed-mean precision, validation count pooled per calendar year: {names_of(q_cal, 'mean_ok')}; worst-seed precision (either rate): {names_of(q_cal, 'worst_seed_ok')}.
{chr(10).join(pooled_lines)}

**Forward-label criterion** (seed-mean step_up precision >= {FWD_MIN_PRECISION:g}, >= {FWD_MIN_VAL_PER_YEAR:g} validation events per symbol-year, |pooled median lag| <= {LAG_NEAR_ZERO_H:g} h):

{fwd_table}

**Caveats.** The simulated calendar has about 7 bursts per year per seed (jumps: 4), so each seed's precision / recall rests on few events; see `n_*_total` in
summary.csv. Validation bars carry no truth labels: the validation column is a count only. The simulation uses the repository's DGPs (t5 / t3 GARCH noise),
so false-trigger rates on real bars can differ.
"""
    return head


# -------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "sim_study.yaml")
    ap.add_argument("--seed", type=int, default=0, help="first simulation seed; seeds are seed, seed + 1, ...")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--quick", action="store_true", help=f"{QUICK_SEEDS} seed, {QUICK_DAYS} days per path")
    ap.add_argument("--n-days", type=int, default=None, help="days per simulated path (default: config n_days; quick: 120)")
    ap.add_argument("--n-seeds", type=int, default=None, help="number of seeds (default: config n_seeds; quick: 1)")
    ap.add_argument("--dgps", nargs="+", default=list(DGPS), help=f"DGP entries of the config (default {list(DGPS)})")
    ap.add_argument("--bars", type=Path, default=DEFAULT_BARS, help="validation bars parquet (symbol, bar_id, close_time, x, missing)")
    ap.add_argument("--no-validation", action="store_true", help="skip the real-bars counts")
    ap.add_argument("--docs", type=Path, default=None, help=f"markdown copy (default for full runs: {DEFAULT_DOCS})")
    ap.add_argument("--overwrite-docs", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    if not args.no_validation:
        PE.refuse_sealed_path(args.bars)                         # CLAUDE.md rule 1, before anything is written
    cfg = R.load_study_config(args.config, quick=False)
    n_days = int(args.n_days if args.n_days is not None else (QUICK_DAYS if args.quick else cfg["n_days"]))
    n_seeds = int(args.n_seeds if args.n_seeds is not None else (QUICK_SEEDS if args.quick else cfg["n_seeds"]))
    seeds = [args.seed + i for i in range(n_seeds)]
    unknown = [d for d in args.dgps if d not in (cfg.get("regimes") or {}) and d not in S.FAMILIES]
    if unknown:
        raise SystemExit(f"unknown DGP entries {unknown}")
    defs = sweep_definitions()
    g = _geometry(cfg)
    run_dir = R.make_run_dir(args.out, "event_sweep", args.seed, args.quick)
    meta = R.base_meta(ROOT, run_dir, args.seed, cfg, sys.argv)
    print(f"run_dir={run_dir}\n{len(defs)} definitions x {len(args.dgps)} DGPs x {len(seeds)} seeds x {n_days} days; "
          f"window {WINDOW_DAYS:g} d = {g['window_bars']} bars; separation {g['sep']} bars; warm-up {g['warm']} bars", flush=True)
    sim_rows, lag_rows = simulate_rows(cfg, args.dgps, seeds, n_days, defs, g)
    sim, lags = pd.DataFrame(sim_rows), pd.DataFrame(lag_rows, columns=["definition", "start_bar", "lag_h", "dgp", "family", "seed"])
    sim.to_csv(run_dir / "sweep.csv", index=False)
    lags.to_csv(run_dir / "lags.csv", index=False)
    val, vinfo = None, {"bars_path": None}
    if not args.no_validation:
        vrows, vinfo = validation_rows(args.bars, defs, g)
        val = pd.DataFrame(vrows)
        val.to_csv(run_dir / "validation.csv", index=False)
    summ = summarize(sim, val, vinfo.get("clusters"), lags)
    summ.to_csv(run_dir / "summary.csv", index=False)
    meta.update({"mode": "event_definition_sweep", "seeds": seeds, "n_days": n_days, "dgps": list(args.dgps),
                 "definitions": [d.name for d in defs], "window_days": WINDOW_DAYS, "window_bars": g["window_bars"],
                 "stride": g["stride"], "L": g["L"], "min_separation": g["sep"], "warm": g["warm"], "scheduled_types": list(SCHEDULED_TYPES),
                 "forward_definitions": [{"name": d.name, "forward_hours": d.rv_hours, "ref_hours": d.ref_hours or d.rv_hours, "k_mult": d.k_mult}
                                         for d in defs if d.kind == "fwd"],
                 "forward_criterion": {"min_precision": FWD_MIN_PRECISION, "min_validation_per_symbol_year": FWD_MIN_VAL_PER_YEAR,
                                       "abs_median_lag_h": LAG_NEAR_ZERO_H},
                 "window_hit": "scheduled start in [d, d + L x stride) bars after the declared event bar d",
                 "validation": vinfo, "criterion": {"min_precision": MIN_PRECISION, "min_validation_per_year": MIN_VAL_PER_YEAR},
                 "current_rule_cross_check": "every (series, k) of the 24h / persistence-1 variants was asserted equal to evf.metrics.shift_events"})
    md = build_markdown(summ, defs, args.dgps, meta)
    (run_dir / "sweep.md").write_text(md)
    meta["elapsed_seconds"] = time.perf_counter() - t0
    R.write_meta(run_dir, meta)
    docs = args.docs if args.docs is not None else (None if args.quick else DEFAULT_DOCS)
    if docs is not None:
        if Path(docs).exists() and not args.overwrite_docs:
            print(f"NOT writing {docs}: it exists (pass --overwrite-docs)", flush=True)
        else:
            Path(docs).write_text(md)
            print(f"wrote {docs}", flush=True)
    print("\n" + md)
    print(f"wrote {run_dir} ({meta['elapsed_seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    sys.exit(main())
