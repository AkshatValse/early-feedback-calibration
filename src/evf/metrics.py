"""Evaluation metrics and diagnostics on per-forecast tables.

Implements docs/evaluation_protocol.md (metrics 1-6, stationary block bootstrap, HAC Diebold-Mariano,
Holm) and the diagnostics D1-D9 of docs/phase0_review.md section 3, all on a pandas table ``fc`` with one
row per issued forecast of ONE run (one asset x horizon x level x base x calibrator x seed).

Columns of ``fc`` (``forecast_table`` builds one from an ``EarlyFeedbackCalibrator``):

    issue_bar, end_bar   int    origin bar t and t + H; the target covers bars (t, t + H]
    base_log_upper       float  b_i, the base forecaster's log bound
    theta                float  integrator state at issue
    correction           float  c_i, the window correction at issue
    log_upper            float  log u_i = b_i + theta_i + c_i
    y                    float  realized target Y_i; NaN when unknown
    err                  float  1{Y_i > u_i}; NaN for void forecasts
    void                 bool   excluded from every metric (ADR-003)
    y_known              bool   False for a certain miss whose Y is unknown (gap after confirmation): it
                                counts in exceedance and recovery metrics but not in the quantile score
    detect_bar           float  bar at which the miss was confirmed (partial sum > u_i); NaN if never
    regime               str    label of the origin (e.g. calm / post_up / post_down / long_calm)
    oracle_log_upper     float  optional, simulation only: the DGP's conditional log quantile (D6)

Conventions
- ``alpha`` is always the nominal miss rate (0.10, 0.05); ``level`` = 1 - alpha is the quantile level of
  the bound (0.90, 0.95). Passing alpha where level is expected is the obvious foot-gun: ``pinball`` warns
  when ``level < 0.5``.
- Events are a DataFrame with columns ``bar`` (first bar of the new regime) and ``kind`` in {"up", "down"};
  ``shift_events`` produces them, or any list of dicts with those keys works (the pilot's format).
- Origins are the rows sorted by ``issue_bar``. "The next L origins after an event at bar b" are the L
  rows starting at the first row with ``issue_bar >= b``.
- A void forecast is excluded from every statistic. Rows are never edited.
- Every stochastic function takes a ``numpy.random.Generator`` (or an int seed) explicitly.
- Two resampling units. Origin-level statistics (D5, D9, exceedance, width, quantile score) use the
  stationary block bootstrap over origins (``stationary_block_bootstrap_indices`` + ``paired_bootstrap_ci``).
  Event-level statistics (H1: excess misses after up events) use the EVENT as the independent unit:
  ``event_bootstrap_indices`` + ``event_bootstrap_ci`` on the per-event paired differences from
  ``excess_misses_after``. A block bootstrap over pooled post-event origins is NOT valid for H1 (the
  block length exceeds L and circular blocks straddle unrelated events).
- Post-event windows must not overlap: ``excess_misses_after`` raises (or warns and drops, ``on_overlap``)
  when two same-kind events are closer than L origins.
- Recovery (``time_to_recover``) is one-sided by default: an event is "recovered" once the trailing miss
  rate is no more than ``tol`` ABOVE alpha (H1 is about excess misses; post-burst over-coverage is not a
  failure to recover). ``two_sided=True`` keeps the symmetric variant.
"""
from __future__ import annotations

import math
import warnings
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy import stats

from evf.calibration import EarlyFeedbackCalibrator, pending_count, window_feasibility

__all__ = [
    "forecast_table", "exceedance", "exceedance_by", "pinball", "pinball_scores", "quantile_score",
    "quantile_score_by", "loss_differential", "mean_log_width", "mean_log_width_by", "matched_coverage_width",
    "shift_events", "event_origin_index", "post_event_mask", "excess_misses_after", "time_to_recover",
    "lead_times", "d1_c_profile", "d2_feasibility", "d3_theta_by_regime", "d4_conditional",
    "d5_paired_conditional_miss", "d6_oracle_gap", "d8_excess_width_hours", "d9_null_stats",
    "stationary_block_bootstrap_indices", "paired_bootstrap_ci", "event_bootstrap_indices",
    "event_bootstrap_ci", "hac_lag", "diebold_mariano_hac", "holm", "headline",
]

OVERLAP_POLICIES = ("raise", "drop")

REQUIRED_COLUMNS = ("issue_bar", "end_bar", "base_log_upper", "theta", "correction", "log_upper", "err", "void")
EVENT_KINDS = ("up", "down")
EPS = 1e-12          # tolerance for c == 0 / |c| == cmax comparisons
_INT_EPS = 1e-9      # tolerance for integer thresholds derived from alpha * W


# ================================================================================ table helpers
def forecast_table(cal: EarlyFeedbackCalibrator, x, regime=None) -> pd.DataFrame:
    """Build the per-forecast table of one calibrator run from its forecasts and the increment series x.

    y_i = sum of x over bars (issue_bar, end_bar]; NaN for void forecasts, for certain misses with an
    unknown Y (y_known False) and for forecasts whose window extends past the end of x. ``regime`` is an
    optional per-forecast label sequence (defaults to "unlabelled").
    """
    x = np.asarray(x, dtype=float)
    cs = np.concatenate([[0.0], np.nancumsum(x)])
    F = cal.forecasts
    n = len(F)
    issue = np.fromiter((f.issue_bar for f in F), dtype=np.int64, count=n)
    end = np.fromiter((f.end_bar for f in F), dtype=np.int64, count=n)
    void = np.fromiter((f.void for f in F), dtype=bool, count=n)
    y_known = np.fromiter((f.y_known for f in F), dtype=bool, count=n)
    err = np.array([np.nan if f.err is None else float(f.err) for f in F], dtype=float)
    detect = np.array([np.nan if f.detect_bar is None else float(f.detect_bar) for f in F], dtype=float)
    hi = np.minimum(end + 1, x.shape[0])
    lo = np.minimum(issue + 1, x.shape[0])
    y = cs[hi] - cs[lo]
    y[void | ~y_known | (end + 1 > x.shape[0])] = np.nan
    if regime is None:
        reg = np.full(n, "unlabelled", dtype=object)
    else:
        reg = np.asarray(regime).astype(str)
        if reg.shape[0] != n:
            raise ValueError(f"regime has {reg.shape[0]} labels for {n} forecasts")
    return pd.DataFrame({
        "idx": np.fromiter((f.idx for f in F), dtype=np.int64, count=n),
        "issue_bar": issue, "end_bar": end,
        "base_log_upper": np.fromiter((f.base_log_upper for f in F), dtype=float, count=n),
        "theta": np.fromiter((f.theta for f in F), dtype=float, count=n),
        "correction": np.fromiter((f.correction for f in F), dtype=float, count=n),
        "log_upper": np.log(np.fromiter((f.upper for f in F), dtype=float, count=n)),
        "y": y, "err": err, "void": void, "y_known": y_known, "detect_bar": detect,
        "tail": np.fromiter((f.tail for f in F), dtype=bool, count=n),
        "regime": reg,
    })


def _check(fc: pd.DataFrame, *cols: str) -> pd.DataFrame:
    missing = [c for c in (*REQUIRED_COLUMNS, *cols) if c not in fc.columns]
    if missing:
        raise KeyError(f"fc lacks columns {missing}")
    return fc


def _valid(fc: pd.DataFrame) -> np.ndarray:
    """Non-void rows with a resolved outcome (certain misses with unknown Y included, ADR-003)."""
    return (~fc["void"].to_numpy(dtype=bool)) & ~np.isnan(fc["err"].to_numpy(dtype=float))


def _sorted(fc: pd.DataFrame, *cols: str) -> pd.DataFrame:
    f = _check(fc, *cols).sort_values("issue_bar", kind="stable").reset_index(drop=True)
    ib = f["issue_bar"].to_numpy()
    if ib.shape[0] > 1 and np.any(np.diff(ib) <= 0):
        raise ValueError("fc must hold a single run: issue_bar must be strictly increasing")
    return f


def _aligned(fc: pd.DataFrame, reference_fc: pd.DataFrame, *cols: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    f, r = _sorted(fc, *cols), _sorted(reference_fc, *cols)
    if not np.array_equal(f["issue_bar"].to_numpy(), r["issue_bar"].to_numpy()):
        raise ValueError("fc and reference_fc must be issued at the same origins")
    return f, r


def _cumsum0(v: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(v, dtype=float)])


def _nanmean(v: np.ndarray) -> float:
    return float(np.mean(v)) if v.size else float("nan")


# ============================================================================= protocol metrics
def exceedance(fc: pd.DataFrame) -> float:
    """Metric 1: empirical miss rate over non-void forecasts."""
    f = _check(fc)
    v = _valid(f)
    return _nanmean(f["err"].to_numpy(dtype=float)[v])


def exceedance_by(fc: pd.DataFrame, by: str = "regime") -> pd.DataFrame:
    """Exceedance per group (columns n, exceedance; index = group label)."""
    f = _check(fc, by)
    g = f.loc[_valid(f)].groupby(by, sort=True)["err"]
    return pd.DataFrame({"n": g.size(), "exceedance": g.mean()})


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1); got {level}")
    if level < 0.5:
        warnings.warn(f"level={level} < 0.5: `level` is the quantile level 1 - alpha (e.g. 0.90), not alpha",
                      stacklevel=3)


def pinball(u, y, level: float, scale: str = "log") -> np.ndarray:
    """GPL quantile score S(u, y) = (1{y <= u} - level) (g(u) - g(y)), g = log ('log') or identity ('raw').

    Consistent for the `level`-quantile (level = 1 - alpha) because g is increasing; NaN where y is NaN.
    """
    _check_level(level)
    u = np.asarray(u, dtype=float)
    y = np.asarray(y, dtype=float)
    if scale == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            gu, gy = np.log(u), np.log(y)
    elif scale == "raw":
        gu, gy = u, y
    else:
        raise ValueError(f"scale must be 'log' or 'raw'; got {scale!r}")
    with np.errstate(invalid="ignore"):
        return ((y <= u).astype(float) - level) * (gu - gy)


def pinball_scores(fc: pd.DataFrame, level: float, scale: str = "log") -> np.ndarray:
    """Per-row quantile score aligned with fc's rows; NaN where unscorable (void, Y unknown, y <= 0 on log)."""
    f = _check(fc, "y")
    y = f["y"].to_numpy(dtype=float)
    u = np.exp(f["log_upper"].to_numpy(dtype=float))
    ok = _valid(f) & ~np.isnan(y)
    if "y_known" in f.columns:
        ok &= f["y_known"].to_numpy(dtype=bool)
    if scale == "log":
        ok &= y > 0
    s = np.full(len(f), np.nan)
    if ok.any():
        s[ok] = pinball(u[ok], y[ok], level, scale)
    return s


def quantile_score(fc: pd.DataFrame, level: float, scale: str = "log") -> float:
    """Metric 2: mean GPL quantile score over scorable forecasts."""
    s = pinball_scores(fc, level, scale)
    return _nanmean(s[~np.isnan(s)])


def quantile_score_by(fc: pd.DataFrame, level: float, scale: str = "log", by: str = "regime") -> pd.DataFrame:
    f = _check(fc, "y", by)
    d = pd.DataFrame({by: f[by].to_numpy(), "score": pinball_scores(f, level, scale)}).dropna()
    g = d.groupby(by, sort=True)["score"]
    return pd.DataFrame({"n": g.size(), "quantile_score": g.mean()})


def loss_differential(fc_a: pd.DataFrame, fc_b: pd.DataFrame, level: float, scale: str = "log") -> np.ndarray:
    """d_t = S_a(t) - S_b(t) per origin (sorted by issue_bar), NaN where either side is unscorable;
    the input to `diebold_mariano_hac`."""
    a, b = _aligned(fc_a, fc_b, "y")
    return pinball_scores(a, level, scale) - pinball_scores(b, level, scale)


def mean_log_width(fc: pd.DataFrame) -> float:
    """Metric 3 (tightness): mean log upper bound over non-void forecasts."""
    f = _check(fc)
    return _nanmean(f["log_upper"].to_numpy(dtype=float)[_valid(f)])


def mean_log_width_by(fc: pd.DataFrame, by: str = "regime") -> pd.DataFrame:
    f = _check(fc, by)
    g = f.loc[_valid(f)].groupby(by, sort=True)["log_upper"]
    return pd.DataFrame({"n": g.size(), "mean_log_width": g.mean()})


def matched_coverage_width(rows, alpha: float, eta_col: str = "eta", exceedance_col: str = "exceedance",
                           width_col: str = "mean_log_width", multi: str = "mean", details: bool = False):
    """H2 helper: mean log width of one arm at exceedance == alpha, interpolated along its eta sweep.

    `rows` are the summary rows of ONE arm in one cell (DGP x base x K x level, any number of seeds): a
    DataFrame or list of dicts with columns `eta_col`, `exceedance_col`, `width_col`. Rows sharing an eta
    (e.g. seeds) are averaged first. The sweep is the polyline (exceedance(eta), width(eta)) in increasing
    eta; the matched-coverage width is the width where that polyline crosses exceedance = alpha, linearly
    interpolated within the crossing segment. A node with exceedance == alpha exactly is a crossing.
    If the sweep crosses alpha more than once (exceedance not monotone in eta) the crossings are combined
    by `multi` ('mean' or 'min'). NaN when alpha lies outside [min, max] of the sweep's exceedance, when
    fewer than two finite rows exist (a single row counts only on an exact hit), or when no crossing.
    Returns a float, or with `details` a dict(width, n_crossings, n_eta, exc_min, exc_max, segments).
    """
    if multi not in ("mean", "min"):
        raise ValueError(f"multi must be 'mean' or 'min'; got {multi!r}")
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    need = [eta_col, exceedance_col, width_col]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f"rows lack columns {missing}")
    d = df[need].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    out = {"width": float("nan"), "n_crossings": 0, "n_eta": 0, "exc_min": float("nan"),
           "exc_max": float("nan"), "segments": []}
    if len(d) == 0:
        return out if details else out["width"]
    g = d.groupby(eta_col, sort=True)[[exceedance_col, width_col]].mean()
    etas = g.index.to_numpy(dtype=float)
    e = g[exceedance_col].to_numpy(dtype=float)
    w = g[width_col].to_numpy(dtype=float)
    out.update({"n_eta": int(etas.shape[0]), "exc_min": float(e.min()), "exc_max": float(e.max())})
    if not (e.min() <= alpha <= e.max()):
        return out if details else out["width"]
    vals: list[float] = []
    segs: list[tuple[float, float]] = []
    for i in range(e.shape[0]):
        if e[i] == alpha:
            vals.append(float(w[i]))
            segs.append((float(etas[i]), float(etas[i])))
    for i in range(e.shape[0] - 1):
        e0, e1 = e[i], e[i + 1]
        if (e0 < alpha < e1) or (e1 < alpha < e0):
            t = (alpha - e0) / (e1 - e0)
            vals.append(float(w[i] + t * (w[i + 1] - w[i])))
            segs.append((float(etas[i]), float(etas[i + 1])))
    if vals:
        out["width"] = float(np.mean(vals)) if multi == "mean" else float(np.min(vals))
    out["n_crossings"] = len(vals)
    out["segments"] = segs
    return out if details else out["width"]


# ================================================================================ shift events
def shift_events(x, bars_per_day: int, k_mult: float, median_days: int = 30,
                 min_separation: Optional[int] = None, down_mult: Optional[float] = None) -> pd.DataFrame:
    """Protocol item 4: ex-post shift events from trailing 24h RV vs the trailing `median_days` median.

    rv[k]  = sum of x over the `bars_per_day` bars ending at k (inclusive); NaN if any bar is missing.
    ref[k] = median of rv over the `median_days * bars_per_day` bars ending at k - bars_per_day, i.e. over
             the days *before* the current 24h window, so a burst does not enter its own reference.
    An "up" event is a bar where rv/ref crosses above k_mult; a "down" event where it crosses below
    down_mult (default 1/k_mult). Successive events of the same kind are at least `min_separation` bars
    apart (default one day). Note that the end of a burst shorter than ~median_days/2 is NOT a down
    event: the reference median has not adapted, so the ratio returns to ~1, not below 1/k.
    Returns a DataFrame with columns bar, kind, ratio, rv, ref sorted by bar.
    """
    x = np.asarray(x, dtype=float)
    bpd = int(bars_per_day)
    if bpd < 1 or k_mult <= 1.0:
        raise ValueError("need bars_per_day >= 1 and k_mult > 1")
    sep = bpd if min_separation is None else int(min_separation)
    dm = (1.0 / k_mult) if down_mult is None else float(down_mult)
    s = pd.Series(x)
    rv = s.rolling(bpd, min_periods=bpd).sum()
    ref = rv.shift(bpd).rolling(median_days * bpd, min_periods=median_days * bpd).median()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (rv / ref).to_numpy(dtype=float)
    prev = np.roll(ratio, 1)
    prev[0] = np.nan
    ok = ~np.isnan(ratio) & ~np.isnan(prev)
    masks = {"up": ok & (ratio > k_mult) & (prev <= k_mult),
             "down": ok & (ratio < dm) & (prev >= dm)}
    rv_a, ref_a = rv.to_numpy(dtype=float), ref.to_numpy(dtype=float)
    rows = []
    for kind, mask in masks.items():
        last = -np.inf
        for k in np.flatnonzero(mask):
            if k - last >= sep:
                rows.append({"bar": int(k), "kind": kind, "ratio": float(ratio[k]),
                             "rv": float(rv_a[k]), "ref": float(ref_a[k])})
                last = k
    ev = pd.DataFrame(rows, columns=["bar", "kind", "ratio", "rv", "ref"])
    return ev.sort_values("bar", kind="stable").reset_index(drop=True)


def _events_frame(events) -> pd.DataFrame:
    ev = events if isinstance(events, pd.DataFrame) else pd.DataFrame(list(events))
    if len(ev) == 0:
        return pd.DataFrame({"bar": pd.Series(dtype=np.int64), "kind": pd.Series(dtype=object)})
    if not {"bar", "kind"} <= set(ev.columns):
        raise KeyError("events need columns 'bar' and 'kind'")
    return ev.sort_values("bar", kind="stable").reset_index(drop=True)


def _origin_index_sorted(f: pd.DataFrame, bars) -> np.ndarray:
    return np.searchsorted(f["issue_bar"].to_numpy(), np.asarray(bars), side="left")


def event_origin_index(fc: pd.DataFrame, events) -> np.ndarray:
    """j0 per event: the first origin (row of fc sorted by issue_bar) with issue_bar >= event bar.
    Equals len(fc) for an event after the last origin."""
    f = _sorted(fc)
    ev = _events_frame(events)
    return _origin_index_sorted(f, ev["bar"].to_numpy())


def _post_event_mask_sorted(f: pd.DataFrame, ev: pd.DataFrame, L: int, kind: Optional[str]) -> np.ndarray:
    n = len(f)
    mask = np.zeros(n, dtype=bool)
    if kind is not None:
        ev = ev[ev["kind"] == kind]
    for j0 in _origin_index_sorted(f, ev["bar"].to_numpy()):
        mask[j0: min(j0 + L, n)] = True
    return mask


def post_event_mask(fc: pd.DataFrame, events, L: int, kind: Optional[str] = None) -> np.ndarray:
    """Boolean mask (over fc sorted by issue_bar) of the L origins after each event of `kind` (or any)."""
    return _post_event_mask_sorted(_sorted(fc), _events_frame(events), int(L), kind)


def _overlap_filter(j0s: np.ndarray, kinds: np.ndarray, n: int, L: int, on_overlap: str) -> np.ndarray:
    """Boolean keep-mask over events (sorted by bar): same-kind events whose first post-event origins are
    fewer than L origins apart have overlapping windows. 'raise' -> ValueError naming the pairs; 'drop' ->
    keep the earlier event of each overlapping run (greedy, like shift_events' min_separation), warn with
    the count. Events past the last origin (j0 >= n) are ignored by the check and never kept."""
    if on_overlap not in OVERLAP_POLICIES:
        raise ValueError(f"on_overlap must be one of {OVERLAP_POLICIES}; got {on_overlap!r}")
    keep = np.zeros(j0s.shape[0], dtype=bool)
    last: dict[str, tuple[int, int]] = {}
    clashes: list[tuple[int, int, int]] = []
    for i, (j0, kind) in enumerate(zip(j0s, kinds)):
        j0 = int(j0)
        if j0 >= n:
            continue
        prev = last.get(kind)
        if prev is not None and j0 - prev[1] < L:
            clashes.append((prev[0], i, j0 - prev[1]))
            continue
        keep[i] = True
        last[kind] = (i, j0)
    if clashes:
        desc = ", ".join(f"events {a} and {b} ({gap} origins apart)" for a, b, gap in clashes[:5])
        if on_overlap == "raise":
            raise ValueError(f"{len(clashes)} same-kind event pair(s) closer than L={L} origins: {desc}; "
                             f"thin the events (e.g. shift_events(min_separation=L*stride)) or pass on_overlap='drop'")
        warnings.warn(f"dropping {len(clashes)} event(s) whose post-event window overlaps an earlier same-kind "
                      f"event (L={L}): {desc}", stacklevel=3)
    return keep


def excess_misses_after(fc: pd.DataFrame, events, L: int, alpha: float, require_full: bool = True,
                        on_overlap: str = "raise") -> pd.DataFrame:
    """Protocol item 4 / H1: misses - alpha * n over the L origins after each event (n = non-void count).

    One row per event with columns event, bar, kind, j0, n_origins, n_valid, misses, excess, complete.
    Events with fewer than L origins available are dropped when require_full (default), so that the same
    event set is used for every method on the same origins.

    Post-event windows of same-kind events must not overlap (the event is the independent unit of the H1
    bootstrap and a miss must be credited to one event): if two same-kind events have first post-event
    origins fewer than L apart, `on_overlap='raise'` (default) raises ValueError and `on_overlap='drop'`
    warns and keeps only the earlier event of each overlapping run. The check uses origins, not bars, so
    it is identical for every method evaluated on the same origins.
    """
    f = _sorted(fc)
    ev = _events_frame(events)
    n = len(f)
    L = int(L)
    v = _valid(f)
    cs_e = _cumsum0(np.where(v, f["err"].to_numpy(dtype=float), 0.0))
    cs_v = _cumsum0(v)
    j0s = _origin_index_sorted(f, ev["bar"].to_numpy())
    keep = _overlap_filter(j0s, ev["kind"].to_numpy(), n, L, on_overlap)
    rows = []
    for i, (j0, bar, kind) in enumerate(zip(j0s, ev["bar"].to_numpy(), ev["kind"].to_numpy())):
        j0 = int(j0)
        if j0 >= n or not keep[i]:
            continue
        j1 = min(j0 + L, n)
        complete = j0 + L <= n
        if require_full and not complete:
            continue
        n_valid = int(cs_v[j1] - cs_v[j0])
        misses = int(round(cs_e[j1] - cs_e[j0]))
        rows.append({"event": i, "bar": int(bar), "kind": kind, "j0": j0, "n_origins": j1 - j0,
                     "n_valid": n_valid, "misses": misses, "excess": misses - alpha * n_valid,
                     "complete": complete})
    return pd.DataFrame(rows, columns=["event", "bar", "kind", "j0", "n_origins", "n_valid", "misses",
                                       "excess", "complete"])


def time_to_recover(fc: pd.DataFrame, events, alpha: float, tol: float, window: int,
                    two_sided: bool = False, max_origins: Optional[int] = None) -> pd.DataFrame:
    """Protocol item 4: origins until the trailing-`window` exceedance has come back down to alpha + tol.

    For an event with first post-event origin j0, the rolling exceedance at origin j0 + t (t >= window - 1)
    is the miss rate of the non-void forecasts issued at origins j0 + t - window + 1 ... j0 + t, so the
    window lies entirely after the event. `origins_to_recover` = t + 1 for the first t at which the
    recovery condition holds; its minimum is `window`; NaN if it never happens within the series (or
    within `max_origins`).

    Direction (M5). The default `two_sided=False` is ONE-SIDED: recovered iff rate - alpha <= tol, i.e.
    recovery from EXCESS misses, the H1 direction. Post-burst over-coverage (rate < alpha - tol) then
    counts as recovered, which is the intended reading: a calibrator that widens too much after a burst
    is penalised by the width metrics (H2/H3), not by a longer recovery time. `two_sided=True` requires
    |rate - alpha| <= tol instead; because the trailing rate lives on the lattice {0, 1/window, ...},
    with window = 24 and tol = 0.02 that means exactly 2 misses (alpha 0.10) or 1 miss (0.05) in the
    window and zero misses never count, so the two-sided variant is reported only as a sensitivity.
    """
    f = _sorted(fc)
    ev = _events_frame(events)
    n = len(f)
    W = int(window)
    v = _valid(f)
    cs_e = _cumsum0(np.where(v, f["err"].to_numpy(dtype=float), 0.0))
    cs_v = _cumsum0(v)
    rows = []
    for i, (j0, bar, kind) in enumerate(zip(_origin_index_sorted(f, ev["bar"].to_numpy()),
                                            ev["bar"].to_numpy(), ev["kind"].to_numpy())):
        j0 = int(j0)
        if j0 >= n:
            continue
        last = n - 1 if max_origins is None else min(n - 1, j0 + int(max_origins) - 1)
        ends = np.arange(j0 + W - 1, last + 1)
        rec, rate_at = np.nan, np.nan
        if ends.size:
            num = cs_e[ends + 1] - cs_e[ends + 1 - W]
            den = cs_v[ends + 1] - cs_v[ends + 1 - W]
            with np.errstate(invalid="ignore", divide="ignore"):
                rate = np.where(den > 0, num / np.maximum(den, 1), np.nan)
            dev = rate - alpha
            hit = (np.abs(dev) <= tol) if two_sided else (dev <= tol)
            hit &= ~np.isnan(rate)
            if hit.any():
                k = int(np.argmax(hit))
                rec, rate_at = float(ends[k] - j0 + 1), float(rate[k])
        rows.append({"event": i, "bar": int(bar), "kind": kind, "j0": j0, "origins_to_recover": rec,
                     "exceedance_at_recovery": rate_at, "origins_searched": int(last - j0 + 1)})
    return pd.DataFrame(rows, columns=["event", "bar", "kind", "j0", "origins_to_recover",
                                       "exceedance_at_recovery", "origins_searched"])


def lead_times(fc: pd.DataFrame, early_only: bool = True) -> np.ndarray:
    """Metric 6: horizon bars remaining at detection, end_bar - detect_bar, for each confirmed miss of a
    non-void forecast. With early_only (default) misses confirmed only at the horizon (lead 0) are dropped."""
    f = _check(fc, "detect_bar")
    d = f["detect_bar"].to_numpy(dtype=float)
    end = f["end_bar"].to_numpy(dtype=float)
    ok = ~np.isnan(d) & ~f["void"].to_numpy(dtype=bool)
    lead = (end - d)[ok]
    if early_only:
        lead = lead[lead > 0]
    return lead.astype(np.int64)


# ================================================================================= diagnostics
def _segments(f: pd.DataFrame, v: np.ndarray, by: Optional[str]) -> dict[str, np.ndarray]:
    segs = {"all": v}
    if by is not None and by in f.columns:
        lab = f[by].to_numpy()
        for r in sorted(set(map(str, lab[v]))):
            segs[r] = v & (lab.astype(str) == r)
    return segs


def d1_c_profile(fc: pd.DataFrame, cmax: float, by: Optional[str] = "regime") -> pd.DataFrame:
    """D1: sign/magnitude profile of the correction c, overall ('all') and per regime.

    Columns: n, p_pos, p_neg, p_zero, p_cap (|c| >= cmax), p_cap_pos, p_cap_neg, mean_c, mean_abs_c.
    """
    f = _check(fc)
    v = _valid(f)
    c = f["correction"].to_numpy(dtype=float)
    rows = {}
    for name, m in _segments(f, v, by).items():
        cc = c[m]
        if cc.size == 0:
            continue
        rows[name] = {"n": int(cc.size), "p_pos": float(np.mean(cc > EPS)), "p_neg": float(np.mean(cc < -EPS)),
                      "p_zero": float(np.mean(np.abs(cc) <= EPS)),
                      "p_cap": float(np.mean(np.abs(cc) >= cmax - EPS)),
                      "p_cap_pos": float(np.mean(cc >= cmax - EPS)), "p_cap_neg": float(np.mean(cc <= -cmax + EPS)),
                      "mean_c": float(np.mean(cc)), "mean_abs_c": float(np.mean(np.abs(cc)))}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "segment"
    return out


def _p_at_most(bound: float, n_trials: int, p: float) -> float:
    """P(Bin(n_trials, p) < bound) for a real `bound` (strict inequality)."""
    max_k = math.ceil(bound - _INT_EPS) - 1
    if max_k < 0:
        return 0.0
    return float(stats.binom.cdf(max_k, n_trials, p))


def d2_feasibility(window: int, alpha: float, tau: float, horizon: int, stride: int,
                   overcoverage: float = 0.03) -> dict:
    """D2: feasibility print for (W, alpha, tau, K) — wraps evf.calibration.window_feasibility and adds
    P(tighten) under the null (miss rate alpha) and under `overcoverage` (miss rate alpha - overcoverage)
    for the `gated` rule ((rm + P)/W < alpha - tau) and the `gated_resolved` rule (rm/R < alpha - tau),
    with rm ~ Bin(R, p) i.i.d. (a lower bound in practice: overlapping horizons make rm overdispersed, M1).
    """
    d = dict(window_feasibility(window, alpha, tau, horizon, stride))
    K, P, R = d["K"], d["P_calm"], d["R_calm"]
    p_null, p_over = alpha, max(alpha - overcoverage, 0.0)
    gate_bound = (alpha - tau) * window - P
    v2_bound = (alpha - tau) * R
    d.update({
        "window": int(window), "alpha": alpha, "tau": tau, "horizon": int(horizon), "stride": int(stride),
        "pending_ratio": K / window, "overcoverage": overcoverage,
        "p_tighten_null": _p_at_most(gate_bound, R, p_null),
        "p_tighten_overcov": _p_at_most(gate_bound, R, p_over),
        "p_tighten_v2_null": _p_at_most(v2_bound, R, p_null),
        "p_tighten_v2_overcov": _p_at_most(v2_bound, R, p_over),
    })
    return d


def d3_theta_by_regime(fc: pd.DataFrame, reference_fc: Optional[pd.DataFrame] = None,
                       by: str = "regime") -> pd.DataFrame:
    """D3: mean/sd of theta per regime (and 'all'); with a reference run (e.g. delayed/resolved at the
    same W) also its mean and the difference (M3 predicts a negative shift for gated)."""
    f = _check(fc, by)
    v = _valid(f)
    th = f["theta"].to_numpy(dtype=float)
    rows = {}
    for name, m in _segments(f, v, by).items():
        if m.any():
            rows[name] = {"n": int(m.sum()), "theta_mean": float(th[m].mean()), "theta_sd": float(th[m].std())}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "segment"
    if reference_fc is not None:
        r = _check(reference_fc, by)
        vr = _valid(r)
        thr = r["theta"].to_numpy(dtype=float)
        ref = {name: float(thr[m].mean()) for name, m in _segments(r, vr, by).items() if m.any()}
        out["theta_ref_mean"] = pd.Series(ref).reindex(out.index)
        out["theta_diff"] = out["theta_mean"] - out["theta_ref_mean"]
    return out


def d4_conditional(fc: pd.DataFrame, L: int, events, reference_fc: Optional[pd.DataFrame] = None,
                   by: str = "regime") -> pd.DataFrame:
    """D4: conditional coverage AND conditional mean log width per regime and in the L origins after
    upward ('post_up') and downward ('post_down') events. With `reference_fc` (delayed/none) the table
    also carries the reference's exceedance and width and the mean width excess on the common rows."""
    f = _sorted(fc, by)
    ev = _events_frame(events)
    v = _valid(f)
    err = f["err"].to_numpy(dtype=float)
    lw = f["log_upper"].to_numpy(dtype=float)
    segs = _segments(f, v, by)
    segs["post_up"] = v & _post_event_mask_sorted(f, ev, int(L), "up")
    segs["post_down"] = v & _post_event_mask_sorted(f, ev, int(L), "down")
    ref = None
    if reference_fc is not None:
        _, r = _aligned(f, reference_fc)
        vr = _valid(r)
        ref = (vr, r["err"].to_numpy(dtype=float), r["log_upper"].to_numpy(dtype=float))
    rows = {}
    for name, m in segs.items():
        row = {"n": int(m.sum()), "exceedance": _nanmean(err[m]), "mean_log_width": _nanmean(lw[m])}
        if ref is not None:
            both = m & ref[0]
            row.update({"n_common": int(both.sum()), "exceedance_ref": _nanmean(ref[1][both]),
                        "mean_log_width_ref": _nanmean(ref[2][both]),
                        "width_excess": _nanmean((lw - ref[2])[both])})
        rows[name] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "segment"
    return out


def _forward_window_mean(v: np.ndarray, L: int) -> np.ndarray:
    """m_j = mean of v over origins j+1 ... j+L (NaN entries skipped; NaN if the window is incomplete or
    has no finite entry)."""
    n = v.shape[0]
    fin = ~np.isnan(v)
    cs = _cumsum0(np.where(fin, v, 0.0))
    ck = _cumsum0(fin)
    j = np.arange(n)
    hi = j + 1 + L
    ok = hi <= n
    hi_c = np.minimum(hi, n)
    num = cs[hi_c] - cs[j + 1]
    den = ck[hi_c] - ck[j + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (den > 0), num / np.maximum(den, 1), np.nan)


def _group_mean_rows(m: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Row-wise mean of m over columns where g is True, NaNs skipped (m, g: (..., n))."""
    fin = ~np.isnan(m) & g
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(fin, m, 0.0).sum(axis=-1) / np.where(fin.sum(axis=-1) > 0, fin.sum(axis=-1), np.nan)


def d5_paired_conditional_miss(fc: pd.DataFrame, L: int, rng=None, n_boot: int = 2000, block: int = 168,
                               idx: Optional[np.ndarray] = None, ci_level: float = 0.95) -> dict:
    """D5: miss rate over the next L origins given c > 0 minus the same given c = 0, with a stationary
    block-bootstrap CI over the conditioning origins, plus the same contrast for the counterfactual
    theta-only bound exp(b_i + theta_i) evaluated with y (so the comparison is not circular: the widened
    bound itself prevents misses).

    "Next L origins" after origin j are j+1 ... j+L (the pilot's convention). Eligible conditioning
    origins are non-void with a complete window; origins with c < 0 belong to neither group but stay in
    the index set so that `idx` (from `stationary_block_bootstrap_indices(n_eligible, ...)`) can be shared
    across methods on the same origins. For the counterfactual, a certain miss with unknown Y counts as a
    theta-only miss when c >= 0 (Y >= partial > u >= exp(b + theta)) and is skipped otherwise.
    Returns a dict (n_eligible, n_pos, n_zero, miss_given_pos, miss_given_zero, diff, diff_lo, diff_hi,
    cf_* analogues, n_boot, block, L, idx).
    """
    f = _sorted(fc)
    v = _valid(f)
    err = np.where(v, f["err"].to_numpy(dtype=float), np.nan)
    c = f["correction"].to_numpy(dtype=float)
    y = f["y"].to_numpy(dtype=float) if "y" in f.columns else np.full(len(f), np.nan)
    yk = f["y_known"].to_numpy(dtype=bool) if "y_known" in f.columns else ~np.isnan(y)
    theta_only = np.exp(f["base_log_upper"].to_numpy(dtype=float) + f["theta"].to_numpy(dtype=float))
    cf = np.full(len(f), np.nan)
    known = v & yk & ~np.isnan(y)
    cf[known] = (y[known] > theta_only[known]).astype(float)
    certain = v & ~yk & (err == 1.0) & (c >= -EPS)
    cf[certain] = 1.0

    m_real = _forward_window_mean(err, int(L))
    m_cf = _forward_window_mean(cf, int(L))
    elig = v & ~np.isnan(m_real)
    ne = int(elig.sum())
    mr, mc, ce = m_real[elig], m_cf[elig], c[elig]
    pos, zero = ce > EPS, np.abs(ce) <= EPS

    out = {"L": int(L), "n_eligible": ne, "n_pos": int(pos.sum()), "n_zero": int(zero.sum()),
           "n_neg": int((ce < -EPS).sum()), "n_boot": int(n_boot), "block": int(block), "ci_level": ci_level}

    def contrast(m, g_pos, g_zero):
        return _group_mean_rows(m, g_pos) - _group_mean_rows(m, g_zero)

    out["miss_given_pos"] = float(_group_mean_rows(mr, pos))
    out["miss_given_zero"] = float(_group_mean_rows(mr, zero))
    out["diff"] = float(contrast(mr, pos, zero))
    out["cf_miss_given_pos"] = float(_group_mean_rows(mc, pos))
    out["cf_miss_given_zero"] = float(_group_mean_rows(mc, zero))
    out["cf_diff"] = float(contrast(mc, pos, zero))

    if ne == 0 or n_boot <= 0:
        out.update({"diff_lo": np.nan, "diff_hi": np.nan, "cf_diff_lo": np.nan, "cf_diff_hi": np.nan, "idx": None})
        return out
    if idx is None:
        idx = stationary_block_bootstrap_indices(ne, block, n_boot, rng)
    idx = np.asarray(idx)
    if idx.ndim != 2 or idx.shape[1] != ne:
        raise ValueError(f"idx must have shape (n_boot, {ne}); got {idx.shape}")
    q = [100 * (1 - ci_level) / 2, 100 * (1 + ci_level) / 2]
    for key, m in (("diff", mr), ("cf_diff", mc)):
        boots = contrast(m[idx], pos[idx], zero[idx])
        fin = boots[~np.isnan(boots)]
        lo, hi = (np.percentile(fin, q) if fin.size else (np.nan, np.nan))
        out[key + "_lo"], out[key + "_hi"] = float(lo), float(hi)
        out[key + "_boot"] = boots
    out["idx"] = idx
    return out


def d6_oracle_gap(fc: pd.DataFrame, by: str = "regime") -> pd.DataFrame:
    """D6 (simulation): mean and median of log(u / u_oracle) per regime (and 'all'); requires the
    `oracle_log_upper` column. Also the oracle's own exceedance on rows with known Y (should be ~alpha)."""
    f = _check(fc, "oracle_log_upper", by)
    v = _valid(f)
    gap = f["log_upper"].to_numpy(dtype=float) - f["oracle_log_upper"].to_numpy(dtype=float)
    y = f["y"].to_numpy(dtype=float) if "y" in f.columns else np.full(len(f), np.nan)
    o_err = np.where(~np.isnan(y), (y > np.exp(f["oracle_log_upper"].to_numpy(dtype=float))).astype(float), np.nan)
    rows = {}
    for name, m in _segments(f, v, by).items():
        if not m.any():
            continue
        oe = o_err[m]
        rows[name] = {"n": int(m.sum()), "mean_gap": float(gap[m].mean()), "median_gap": float(np.median(gap[m])),
                      "oracle_exceedance": _nanmean(oe[~np.isnan(oe)])}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "segment"
    return out


def d8_excess_width_hours(fc: pd.DataFrame, reference_fc: pd.DataFrame, events, W: int) -> pd.DataFrame:
    """D8: excess width-origins sum(log u_ours - log u_ref) over the W origins after each event, split by
    whether the extra width prevented a miss (reference missed, ours covered). Units: log units x origins
    (= width-hours at hourly origins). One row per event; also counts of prevented and caused misses."""
    f, r = _aligned(fc, reference_fc)
    ev = _events_frame(events)
    n = len(f)
    both = _valid(f) & _valid(r)
    diff = f["log_upper"].to_numpy(dtype=float) - r["log_upper"].to_numpy(dtype=float)
    e_f, e_r = f["err"].to_numpy(dtype=float), r["err"].to_numpy(dtype=float)
    prevented = both & (e_r == 1.0) & (e_f == 0.0)
    caused = both & (e_r == 0.0) & (e_f == 1.0)
    rows = []
    for i, (j0, bar, kind) in enumerate(zip(_origin_index_sorted(f, ev["bar"].to_numpy()),
                                            ev["bar"].to_numpy(), ev["kind"].to_numpy())):
        j0 = int(j0)
        if j0 >= n:
            continue
        win = np.zeros(n, dtype=bool)
        win[j0: min(j0 + int(W), n)] = True
        m = win & both
        tot = float(diff[m].sum())
        prev = float(diff[m & prevented].sum())
        rows.append({"event": i, "bar": int(bar), "kind": kind, "j0": j0, "n": int(m.sum()),
                     "excess_total": tot, "excess_prevented": prev, "excess_other": tot - prev,
                     "n_prevented": int((m & prevented).sum()), "n_caused": int((m & caused).sum()),
                     "complete": j0 + int(W) <= n})
    return pd.DataFrame(rows, columns=["event", "bar", "kind", "j0", "n", "excess_total", "excess_prevented",
                                       "excess_other", "n_prevented", "n_caused", "complete"])


def d9_null_stats(fc: pd.DataFrame, reference_fc: Optional[pd.DataFrame] = None) -> dict:
    """D9 (primary H3 statistic): E[c], P(c > 0), P(c < 0), mean log width and exceedance, and the mean
    log width relative to a c == 0 reference. With `reference_fc` (a closed-loop c == 0 run such as
    delayed/none on the same origins) the comparison is between runs; without it the reference is the
    open-loop theta-only bound b_i + theta_i of the same run (flagged in 'reference')."""
    f = _sorted(fc)
    v = _valid(f)
    c = f["correction"].to_numpy(dtype=float)
    lw = f["log_upper"].to_numpy(dtype=float)
    err = f["err"].to_numpy(dtype=float)
    out = {"n": int(v.sum()), "mean_c": _nanmean(c[v]), "p_cpos": _nanmean((c[v] > EPS).astype(float)),
           "p_cneg": _nanmean((c[v] < -EPS).astype(float)), "p_czero": _nanmean((np.abs(c[v]) <= EPS).astype(float)),
           "mean_log_width": _nanmean(lw[v]), "exceedance": _nanmean(err[v])}
    if reference_fc is None:
        ref_lw = f["base_log_upper"].to_numpy(dtype=float) + f["theta"].to_numpy(dtype=float)
        both = v
        out["reference"] = "theta_only"
    else:
        _, r = _aligned(f, reference_fc)
        both = v & _valid(r)
        ref_lw = r["log_upper"].to_numpy(dtype=float)
        out["reference"] = "reference_fc"
        out["exceedance_ref"] = _nanmean(r["err"].to_numpy(dtype=float)[both])
    out["n_common"] = int(both.sum())
    out["mean_log_width_ref"] = _nanmean(ref_lw[both])
    out["width_diff"] = _nanmean((lw - ref_lw)[both])
    return out


# ========================================================================== bootstrap and tests
def stationary_block_bootstrap_indices(n: int, expected_block: float, n_boot: int, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap: an (n_boot, n) array of resampled positions in 0..n-1.

    Block lengths are Geometric with mean `expected_block`, block starts uniform, indices wrap around
    (circular). Apply the same rows to several aligned series for paired differences. `rng` is a
    numpy.random.Generator or an int seed.
    """
    n, n_boot = int(n), int(n_boot)
    if n < 1 or n_boot < 1 or expected_block < 1:
        raise ValueError("need n >= 1, n_boot >= 1, expected_block >= 1")
    rng = np.random.default_rng(rng)
    p = 1.0 / float(expected_block)
    m = int(math.ceil(2.0 * n * p)) + 10
    while True:
        lengths = rng.geometric(p, size=(n_boot, m)).astype(np.int64)
        cum = np.cumsum(lengths, axis=1)
        if np.all(cum[:, -1] >= n):
            break
        m *= 2
    starts = rng.integers(0, n, size=(n_boot, m))
    kb = np.argmax(cum >= n, axis=1)                     # index of the block that reaches n
    rows = np.arange(n_boot)
    lengths[rows, kb] -= cum[rows, kb] - n               # truncate so every row sums to exactly n
    lengths[np.arange(m)[None, :] > kb[:, None]] = 0
    flat_len = lengths.ravel()
    rep_start = np.repeat(starts.ravel(), flat_len)
    block_pos = np.repeat(np.concatenate([[0], np.cumsum(flat_len)[:-1]]), flat_len)
    offsets = np.arange(n_boot * n) - block_pos
    return ((rep_start + offsets) % n).reshape(n_boot, n)


def paired_bootstrap_ci(stat_fn: Callable[[np.ndarray], float], a, b, idx: np.ndarray, level: float = 0.95) -> dict:
    """Paired bootstrap CI for stat_fn(a) - stat_fn(b) with the SAME resampled positions for both series.
    `stat_fn` maps a 1-D array to a scalar (use NaN-aware functions if the series have NaN, e.g. voids).
    Returns dict(estimate, lo, hi, level, n_boot, boot)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    idx = np.asarray(idx)
    if a.shape != b.shape or a.ndim != 1 or idx.ndim != 2 or idx.shape[1] != a.shape[0]:
        raise ValueError("a and b must be 1-D of equal length n and idx of shape (n_boot, n)")
    est = float(stat_fn(a) - stat_fn(b))
    boot = np.array([stat_fn(a[i]) - stat_fn(b[i]) for i in idx], dtype=float)
    fin = boot[~np.isnan(boot)]
    q = [100 * (1 - level) / 2, 100 * (1 + level) / 2]
    lo, hi = (np.percentile(fin, q) if fin.size else (np.nan, np.nan))
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "level": level, "n_boot": int(boot.shape[0]), "boot": boot}


def event_bootstrap_indices(n_events: int, n_boot: int, rng) -> np.ndarray:
    """H1 resampling unit = the event: an (n_boot, n_events) array of i.i.d. draws from 0..n_events-1
    (ordinary bootstrap over events). Draw it ONCE per panel and share it across every base x method so
    that paired differences use the same resampled events. `rng` is a numpy.random.Generator or an int seed.
    """
    n_events, n_boot = int(n_events), int(n_boot)
    if n_events < 1 or n_boot < 1:
        raise ValueError("need n_events >= 1 and n_boot >= 1")
    rng = np.random.default_rng(rng)
    return rng.integers(0, n_events, size=(n_boot, n_events))


def event_bootstrap_ci(diff_per_event, idx_ev: np.ndarray, level: float = 0.95,
                       min_events: int = 5) -> tuple[float, float, float]:
    """Event-level paired bootstrap CI for a mean per-event difference (H1: excess_ours[e] - excess_ref[e]).

    `diff_per_event` is the 1-D vector of per-event differences (the same event set for both arms, e.g.
    from `excess_misses_after` on identical origins); `idx_ev` comes from `event_bootstrap_indices` with
    n_events = len(diff_per_event). Returns (mean, lo, hi): the sample mean and the percentile CI of the
    resampled means. NaN entries are skipped (nanmean). With fewer than `min_events` finite events the CI
    is suppressed (lo = hi = NaN, mean still reported): a percentile interval over < 5 units is not
    informative and is not to be printed as one. The mean is NaN when no finite entry exists.
    """
    d = np.asarray(diff_per_event, dtype=float).ravel()
    n = d.shape[0]
    fin_d = d[~np.isnan(d)]
    mean = float(fin_d.mean()) if fin_d.size else float("nan")
    if n == 0:
        return mean, float("nan"), float("nan")
    idx = np.asarray(idx_ev)
    if idx.ndim != 2 or idx.shape[1] != n:
        raise ValueError(f"idx_ev must have shape (n_boot, {n}); got {idx.shape}")
    if idx.size and (idx.min() < 0 or idx.max() >= n):
        raise ValueError("idx_ev entries must lie in 0..n_events-1")
    if fin_d.size < int(min_events) or idx.shape[0] == 0:
        return mean, float("nan"), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN resamples -> NaN, dropped below
        boots = np.nanmean(d[idx], axis=1)
    fin = boots[~np.isnan(boots)]
    if fin.size == 0:
        return mean, float("nan"), float("nan")
    q = [100 * (1 - level) / 2, 100 * (1 + level) / 2]
    lo, hi = np.percentile(fin, q)
    return mean, float(lo), float(hi)


def hac_lag(horizon: int, stride: int, mult: int = 1) -> int:
    """Newey-West lag for `diebold_mariano_hac` on loss differentials at periodic origins:
    mult x K, K = pending_count(horizon, stride) = ceil(H/s) - 1 = the number of still-open forecasts at
    an issue, i.e. the overlap-induced MA order of the per-origin scores (protocol: lag >= H/stride - 1;
    sensitivity mult = 2). Returns 0 at K = 0 (H <= s: the plain t-test)."""
    mult = int(mult)
    if mult < 1:
        raise ValueError("mult must be a positive integer")
    return mult * int(pending_count(int(horizon), int(stride)))


def diebold_mariano_hac(d, lag: int) -> dict:
    """Diebold-Mariano test on a loss-differential series with a Newey-West (Bartlett) HAC variance.

    t = mean(d) / sqrt(S / n), S = gamma_0 + 2 sum_{k=1}^{lag} (1 - k/(lag+1)) gamma_k with
    gamma_k = (1/n) sum (d_t - mean)(d_{t+k} - mean). `p_value` is two-sided from N(0, 1) (lag = 0 gives
    the plain t-test up to the 1/n vs 1/(n-1) variance factor). Also the Harvey-Leybourne-Newbold
    small-sample version with h = lag + 1: t_hln = t * sqrt((n + 1 - 2h + h(h-1)/n)/n), p from t(n-1).
    NaN entries are dropped. Returns dict(mean, se, t, p_value, t_hln, p_hln, n, lag).
    """
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = d.shape[0]
    lag = int(lag)
    if n < 2:
        raise ValueError("need at least two finite loss differentials")
    if lag < 0 or lag >= n:
        raise ValueError(f"lag must lie in [0, n); got {lag} with n={n}")
    mean = float(d.mean())
    e = d - mean
    s = float(e @ e) / n
    for k in range(1, lag + 1):
        s += 2.0 * (1.0 - k / (lag + 1.0)) * float(e[:-k] @ e[k:]) / n
    if s <= 0.0:
        se = 0.0
        t = float("inf") * np.sign(mean) if mean != 0.0 else float("nan")
    else:
        se = math.sqrt(s / n)
        t = mean / se
    p = float(2.0 * stats.norm.sf(abs(t))) if np.isfinite(t) else (0.0 if np.isinf(t) else float("nan"))
    h = lag + 1
    corr = (n + 1 - 2 * h + h * (h - 1) / n) / n
    t_hln = t * math.sqrt(corr) if corr > 0 and np.isfinite(t) else t
    p_hln = float(2.0 * stats.t.sf(abs(t_hln), n - 1)) if np.isfinite(t_hln) else p
    return {"mean": mean, "se": se, "t": float(t), "p_value": p, "t_hln": float(t_hln), "p_hln": p_hln,
            "n": int(n), "lag": lag}


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input); reject H_i at level a iff adj_i <= a."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1:
        raise ValueError("pvalues must be 1-D")
    if np.any(np.isnan(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("pvalues must lie in [0, 1]")
    m = p.shape[0]
    order = np.argsort(p, kind="stable")
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ================================================================================== convenience
def headline(fc: pd.DataFrame, alpha: float, cmax: Optional[float] = None) -> dict:
    """The per-run scalar summary used by sweep scripts: counts, exceedance, |exc - alpha|, quantile
    scores (log and raw), mean log width, mean c, P(c > 0) and the number of early detections."""
    f = _check(fc)
    v = _valid(f)
    void = f["void"].to_numpy(dtype=bool)
    yk = f["y_known"].to_numpy(dtype=bool) if "y_known" in f.columns else np.ones(len(f), dtype=bool)
    c = f["correction"].to_numpy(dtype=float)
    out = {"n_issued": int(len(f)), "n_valid": int(v.sum()), "n_void": int(void.sum()),
           "n_certain_miss_unknown_y": int((v & ~yk).sum()), "alpha": alpha}
    exc = exceedance(f)
    out.update({"exceedance": exc, "abs_dev": abs(exc - alpha) if not np.isnan(exc) else np.nan,
                "mean_log_width": mean_log_width(f), "mean_c": _nanmean(c[v]),
                "p_cpos": _nanmean((c[v] > EPS).astype(float))})
    if "y" in f.columns:
        out["quantile_score_log"] = quantile_score(f, 1.0 - alpha, "log")
        out["quantile_score_raw"] = quantile_score(f, 1.0 - alpha, "raw")
    if "detect_bar" in f.columns:
        lt = lead_times(f)
        out.update({"n_early": int(lt.shape[0]), "lead_mean": _nanmean(lt.astype(float))})
    if cmax is not None:
        out["p_cap"] = _nanmean((np.abs(c[v]) >= cmax - EPS).astype(float))
    return out
