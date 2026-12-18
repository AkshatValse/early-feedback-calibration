"""Real-data online runner (Phase 3, tasks 3.4-3.5): calibrators and multi-step conformal baselines on the real bars.

One *panel* is (symbol, horizon H, level 1 - alpha, base model + seed); one *cell* is a panel x calibrator (or
baseline) configuration. For every cell the runner

  1. walks the 5-minute bars of ``bars_train`` then ``bars_val`` of the symbol in bar order (``x`` NaN = missing bar),
     calls ``observe_bar`` for EVERY bar and ``issue`` at every origin that has a finite base bound ``b`` (the
     reference ``evf.calibration.EarlyFeedbackCalibrator`` through ``evf.sim_runner.run_calibrator``: bars before
     issues, ADR-003 void semantics, ``finalize`` at the end);
  2. keeps the calibrator state reached at the end of train as the warm start of validation (one uninterrupted run);
  3. scores the VALIDATION origins with finite features only (``in_eval``): exceedance, GPL quantile scores, log
     width, D1, D3-D6', D8, the H1 block per event set, Lemma 1 on every forecast, K = 0 identities.

Conventions (same as ``evf.metrics`` / ``evf.sim_runner``)
- ``alpha = 1 - level``; ``K = pending_count(H, stride)``; windows ``W = K + window_offset`` (ADR-004).
- Bar *position* ``p = bar_id - bar_min`` (``bar_min`` = first bar of the symbol's series) is the calibrator's
  ``k``; ``issue_bar`` / ``end_bar`` / event bars are positions, ``bar_id`` is added as a column.
- The arm name is ``integrator/correction`` (``[off]`` when ``use_early`` is False); the baselines are ``acmcp``,
  ``mpi`` and ``macp`` (``evf.acmcp``), the ``rolling`` empirical quantile calibrator (phase_plan 3.4: the last W
  resolved residuals ``log Y - b``) and ``base`` (the raw base bound, offset 0, no free parameter: a reference that
  is not entered in the selection).

Information timing and fairness
- The calibrators see the bars exactly as the stream delivers them. The baselines (AcMCP, MPI, MACP, rolling) see the error
  ``e = log Y - b`` of a forecast only at its resolution (the packaged methods never revisit a pending forecast,
  docs/literature.md section 7). Rows of the baselines' error series are the *kept* origins (finite b and a defined
  label); an origin whose outcome is undefined (void window, unknown Y) gets the offset in force (no update). The
  hourly row clock is therefore compressed around gaps: an error is consumed no EARLIER than its real resolution
  time (never look-ahead), possibly later.
- ``KI`` is ``ki_scale`` x the largest finite train error (not the package's look-ahead default).
- Baseline rows are built from the same bars by :func:`outcome_table`, which reproduces the calibrator's own
  bookkeeping (partial sums, confirmed misses before a gap, tail voids) bit for bit (tested against ``run_series``).

Event sets (ADR-005) are computed on train + val bars and kept from the first val origin on:
``expost_k<k>`` (``evf.metrics.shift_events``) and the evaluation-only ``fwd24h_k<k>`` (forward 24h RV over the
30-day median reference, burst not yet visible in the trailing window; look-ahead, identical for every method).

Sealed data. Every input path goes through ``evf.sealed.assert_not_sealed``; nothing under ``processed/test`` is
opened, and the bars files through ``evf.sealed.load_bars_before_sealed``.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import time
import warnings
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

import evf.metrics as M
import evf.sim_runner as R
from evf import acmcp as AC
from evf import bases as B
from evf.calibration import pending_count
from evf.sealed import assert_not_sealed, load_bars_before_sealed

__all__ = [
    "BaselineSpec", "RealData", "BaseRuns", "RealPanel", "PartialMatrix", "BlockRuns", "AcMCPRunner", "MACPRunner",
    "load_config", "validate_config", "calibrator_specs", "baseline_specs", "load_real_data", "load_base_runs",
    "build_panel", "outcome_table", "partial_matrix", "event_sets_for_symbol", "forward_up_events",
    "rv_tercile_labels", "hindsight_offsets", "compress_block_bootstrap", "d5_shared", "h1_block",
    "summarize_cell", "run_panel", "pooled_cluster_h1", "event_clusters", "sha256_file", "acmcp_matrices",
    "acmcp_offsets", "resolve_scorecast_mode", "fc_rows", "FC_COLUMNS", "STREAM_EVAL_BOOT", "STREAM_EVENT_BOOT",
]

# rng sub-streams of this module (evf.sim uses 1-3, sim_runner 7, sim_study 8-9, null_study 5)
STREAM_EVAL_BOOT, STREAM_EVENT_BOOT = 18, 19
TRAIN, VAL = "train", "val"
CALIBRATOR, BASELINE = "calibrator", "baseline"
BASELINE_METHODS = ("acmcp", "mpi", "macp", "rolling", "base")
TUNED_BASELINES = ("acmcp", "mpi", "macp", "rolling")   # "base" (the raw base bound) has no free parameter
SCORECAST_MODES = ("auto", "full", "ma_only", "off")
REGIME_NAMES = ("calm", "mid", "high")        # RV terciles of the trailing-24h RV at the origin (val origins)
EPS = 1e-12

FC_COLUMNS = ["symbol", "horizon", "level", "K", "base", "seed", "kind", "arm", "integrator", "correction",
              "use_early", "eta", "window_offset", "window", "kappa", "tau", "deadband", "cmax", "lr", "ki_scale",
              "gamma", "scorecaster", "idx", "bar_id", "close_time", "split", "issue_bar", "end_bar",
              "base_log_upper", "theta", "correction_c", "log_upper", "y", "err", "void", "y_known", "tail",
              "detect_bar", "partial", "miss_known", "regime", "in_eval"]
_STR_COLS = ("symbol", "base", "kind", "arm", "integrator", "correction", "deadband", "scorecaster", "split", "regime")


# ============================================================================================ configuration
def load_config(path, quick: bool = False, profile: str | None = None) -> dict:
    """Read configs/run_calibrators.yaml. ``profile`` deep-merges ``profiles.<profile>`` over the defaults; ``quick``
    deep-merges the ``quick`` block (after the profile). ``profiles`` and ``quick`` are removed from the result;
    ``cfg['quick_mode']``, ``cfg['profile']`` and ``cfg['config_path']`` record the choice."""
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    profiles = cfg.pop("profiles", {}) or {}
    q = cfg.pop("quick", {}) or {}
    if profile:
        if profile not in profiles:
            raise ValueError(f"unknown profile {profile!r}; choose from {sorted(profiles)}")
        cfg = R.deep_merge(cfg, profiles[profile])
    if quick:
        cfg = R.deep_merge(cfg, q)
    cfg["quick_mode"], cfg["profile"], cfg["config_path"] = bool(quick), profile, str(path)
    return cfg


def _grid_for_baseline(cfg: Mapping, method: str) -> dict:
    g = (cfg.get("baselines") or {}).get(method)
    if not isinstance(g, Mapping) or not g:
        raise ValueError(f"baselines.{method} grid missing")
    return dict(g)


@dataclass(frozen=True)
class BaselineSpec:
    """One configuration of a non-early baseline on the compressed hourly row clock.

    ``acmcp`` / ``mpi`` (``evf.acmcp``) vary the PID learning rate ``lr`` and the saturation scale ``ki_scale``;
    ``macp`` varies the ACI step ``gamma``; ``rolling`` is the rolling empirical quantile calibrator (offset = the
    (1 - alpha) quantile of the last ``window`` RESOLVED residuals log Y - b, resolved-only information like the
    others); ``base`` is the raw base bound (offset 0, no parameter: a reference, not a contestant)."""

    method: str
    lr: float = 0.1
    ki_scale: float = 1.0
    gamma: float = 0.005
    window: int = 0

    def __post_init__(self) -> None:
        if self.method not in BASELINE_METHODS:
            raise ValueError(f"unknown baseline {self.method!r}; choose from {BASELINE_METHODS}")
        if not (self.lr > 0 and self.ki_scale >= 0 and self.gamma > 0):
            raise ValueError("need lr > 0, ki_scale >= 0, gamma > 0")
        if self.method == "rolling" and self.window < 2:
            raise ValueError("the rolling empirical quantile needs window >= 2")

    @property
    def arm(self) -> str:
        return self.method

    @property
    def label(self) -> str:
        if self.method == "macp":
            return f"macp gamma={self.gamma:g}"
        if self.method == "rolling":
            return f"rolling W={self.window}"
        if self.method == "base":
            return "base"
        return f"{self.method} lr={self.lr:g} ki_scale={self.ki_scale:g}"

    def key(self) -> dict:
        """Cell-key columns, aligned with ``CalibratorSpec.key`` (NaN / empty where a factor does not apply)."""
        nan = float("nan")
        pid = self.method in ("acmcp", "mpi")
        return {"kind": BASELINE, "arm": self.arm, "integrator": self.method, "correction": "none",
                "use_early": False, "eta": nan, "window_offset": 0, "kappa": nan, "tau": nan, "deadband": "",
                "cmax": 0.0, "lr": self.lr if pid else nan, "ki_scale": self.ki_scale if pid else nan,
                "gamma": self.gamma if self.method == "macp" else nan}


def calibrator_key(spec: R.CalibratorSpec) -> dict:
    d = {"kind": CALIBRATOR}
    d.update(spec.key())
    d.update({"lr": float("nan"), "ki_scale": float("nan"), "gamma": float("nan")})
    return d


def calibrator_specs(cfg: Mapping) -> list[R.CalibratorSpec]:
    """The calibrator configurations of the run: ``evf.sim_runner.calibrator_grid`` of the grid with the bake-off's
    ``eta_none`` merged in (so the 'none' families get their budget-matching eta grid)."""
    return R.calibrator_grid(R.bakeoff_grid(cfg))


def baseline_specs(cfg: Mapping) -> list[BaselineSpec]:
    """Expand ``baselines`` into configurations: acmcp / mpi over lr x ki_scale, macp over gamma, the rolling
    empirical quantile over its window (when configured) and the raw base (when ``baselines.base`` is true)."""
    out: list[BaselineSpec] = []
    for method in ("acmcp", "mpi"):
        g = _grid_for_baseline(cfg, method)
        out.extend(BaselineSpec(method, lr=float(lr), ki_scale=float(k))
                   for lr, k in itertools.product(g["lr"], g["ki_scale"]))
    g = _grid_for_baseline(cfg, "macp")
    out.extend(BaselineSpec("macp", gamma=float(gm)) for gm in g["gamma"])
    if (cfg.get("baselines") or {}).get("rolling_quantile"):
        out.extend(BaselineSpec("rolling", window=int(w))
                   for w in _grid_for_baseline(cfg, "rolling_quantile")["window"])
    if (cfg.get("baselines") or {}).get("base"):
        out.append(BaselineSpec("base"))
    if len(set(out)) != len(out):
        raise ValueError("baseline grid expansion produced duplicate configurations")
    return out


def validate_config(cfg: Mapping) -> dict:
    """Equal tuning budget per family (CLAUDE.md rule 4) and internal consistency; returns the per-family sizes.

    Raises ``ValueError`` when a bake-off family or a baseline family does not have exactly ``budget``
    configurations, when ``baselines.budget`` differs from ``bakeoff.budget``, or when the delayed/none reference
    (``baselines.reference_eta``) is not in the grid.
    """
    bo = cfg["bakeoff"]
    budget = int(bo["budget"])
    sizes = R.family_sizes(R.bakeoff_grid(cfg), bo)
    missing = [f for f in bo["families"] if f not in sizes]
    bad = {f: n for f, n in sizes.items() if n != budget}
    if missing or bad:
        raise ValueError(f"bake-off budget {budget} violated: missing families {missing}, sizes {bad}")
    bl = cfg["baselines"]
    if int(bl["budget"]) != budget:
        raise ValueError(f"baselines.budget {bl['budget']} != bakeoff.budget {budget}")
    by_method: dict[str, int] = {}
    for s in baseline_specs(cfg):
        by_method[s.method] = by_method.get(s.method, 0) + 1
    wrong = {m: n for m, n in by_method.items() if m in TUNED_BASELINES and n != budget}
    if wrong:
        raise ValueError(f"baseline budget {budget} violated: {wrong}")
    ref = R.CalibratorSpec("delayed", "none", float(bl["reference_eta"]))
    if ref not in set(calibrator_specs(cfg)):
        raise ValueError(f"baselines.reference_eta={bl['reference_eta']} is not in the delayed/none grid")
    if bl["scorecast"] not in SCORECAST_MODES:
        raise ValueError(f"baselines.scorecast must be one of {SCORECAST_MODES}")
    return {**sizes, **by_method}


# ========================================================================================== data loading
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class RealData:
    """The processed train / val origin tables and the per-bar series of every symbol (no sealed data)."""

    tables: dict[str, pd.DataFrame]       # symbol -> train + val origin rows sorted by bar_id (features, labels, split)
    x: dict[str, np.ndarray]              # symbol -> squared returns over bar positions (NaN at missing bars)
    bar_min: dict[str, int]               # symbol -> bar_id of position 0
    sha256: dict[str, str]
    paths: dict[str, str]
    label_check: dict[str, float] = field(default_factory=dict)   # max relative |y_table - y_bars| per symbol, H


def _read_table(path: Path) -> pd.DataFrame:
    assert_not_sealed(path)
    frame = pd.read_parquet(path)
    if "split" in frame.columns and not set(frame["split"].unique()) <= {TRAIN, VAL}:
        raise ValueError(f"{path}: unexpected split values {sorted(frame['split'].unique())}")
    return frame


def load_real_data(data_dir, base_config, symbols: Sequence[str] | None = None,
                   horizons: Sequence[int] = (12, 72, 288)) -> RealData:
    """Read train / val origin tables and bars_train / bars_val (sealed-path checked; the bars go through
    ``load_bars_before_sealed`` with the base config's split dates). Checks that each symbol's bars are
    consecutive, that every origin lies on the bar grid, and that the labels ``y_H`` / ``void_H`` of the table agree
    with the forward sums of the bars (max relative deviation recorded in ``label_check``)."""
    data_dir = Path(data_dir)
    assert_not_sealed(Path(base_config))
    with open(base_config) as fh:
        base_cfg = yaml.safe_load(fh)
    paths = {n: data_dir / f"{n}.parquet" for n in ("train", "val", "bars_train", "bars_val")}
    tables = pd.concat([_read_table(paths["train"]), _read_table(paths["val"])], ignore_index=True)
    bars = pd.concat([load_bars_before_sealed(paths["bars_train"], base_cfg),
                      load_bars_before_sealed(paths["bars_val"], base_cfg)], ignore_index=True)
    syms = list(symbols) if symbols else sorted(tables["symbol"].unique())
    out_t: dict[str, pd.DataFrame] = {}
    out_x: dict[str, np.ndarray] = {}
    out_min: dict[str, int] = {}
    check: dict[str, float] = {}
    for sym in syms:
        t = tables[tables["symbol"] == sym].sort_values("bar_id", kind="stable").reset_index(drop=True)
        b = bars[bars["symbol"] == sym].sort_values("bar_id", kind="stable")
        if t.empty or b.empty:
            raise ValueError(f"no rows for symbol {sym!r}")
        ids = b["bar_id"].to_numpy()
        if np.any(np.diff(ids) != 1):
            raise ValueError(f"{sym}: bar_id is not consecutive")
        bar_min = int(ids[0])
        pos = t["bar_id"].to_numpy() - bar_min
        if pos.min() < 0 or pos.max() >= ids.size:
            raise ValueError(f"{sym}: origins outside the bar series")
        x = b["x"].to_numpy(dtype=float)
        out_t[sym], out_x[sym], out_min[sym] = t, x, bar_min
        cs = np.concatenate([[0.0], np.nancumsum(x)])
        cn = np.concatenate([[0], np.cumsum(np.isnan(x))])
        for H in horizons:
            if f"y_{H}" not in t.columns:
                continue
            hi = np.minimum(pos + H + 1, x.size)
            ok = (pos + H + 1 <= x.size)
            void = (cn[hi] - cn[np.minimum(pos + 1, x.size)]) > 0
            if not np.array_equal(void[ok], t[f"void_{H}"].to_numpy(dtype=bool)[ok]):
                raise ValueError(f"{sym} H={H}: void flags of the table disagree with the NaN bars")
            y = (cs[hi] - cs[np.minimum(pos + 1, x.size)])
            use = ok & ~void
            ty = t[f"y_{H}"].to_numpy(dtype=float)
            denom = np.maximum(np.abs(ty[use]), 1e-300)
            check[f"{sym}/{H}"] = float(np.max(np.abs(y[use] - ty[use]) / denom)) if use.any() else 0.0
    sha = {n: sha256_file(p) for n, p in paths.items()}
    return RealData(out_t, out_x, out_min, sha, {n: str(p) for n, p in paths.items()}, check)


@dataclass
class BaseRuns:
    """Base predictions from one or more contract parquets, grouped by (model, seed)."""

    preds: pd.DataFrame                       # concatenated contract rows (+ no extra columns)
    sources: list[dict]                       # path, sha256, run id (parent directory), rows, models
    keys: list[tuple[str, int]]               # sorted (model, seed) pairs

    def horizons(self, model: str, seed: int, symbol: str, level: float) -> set[int]:
        p = self.preds
        m = p[(p["model"] == model) & (p["seed"] == seed) & (p["symbol"] == symbol)
              & np.isclose(p["level"], level)]
        return set(int(h) for h in m["horizon"].unique())


def load_base_runs(paths: Iterable) -> BaseRuns:
    """Read base-prediction parquets (the contract of ``evf.bases``; both fit_bases and train_tcn output), validate
    each, and refuse a (model, seed, symbol, bar_id, horizon, level) key that appears in two files."""
    frames, sources = [], []
    for p in paths:
        p = Path(p)
        assert_not_sealed(p)
        f = pd.read_parquet(p)
        B.validate_contract(f)
        frames.append(f)
        sources.append({"path": str(p), "run_id": p.parent.name, "sha256": sha256_file(p), "rows": int(len(f)),
                        "models": sorted(f["model"].unique())})
    if not frames:
        raise ValueError("no base-prediction files given")
    preds = pd.concat(frames, ignore_index=True)
    if preds.duplicated(["model", "seed", "symbol", "bar_id", "horizon", "level"]).any():
        dup = preds[preds.duplicated(["model", "seed"], keep=False)].groupby(["model", "seed"]).size()
        raise ValueError("the same (model, seed) predictions appear in more than one file; pass one run per base: "
                         f"{dup.to_dict()}")
    keys = sorted({(str(m), int(s)) for m, s in zip(preds["model"], preds["seed"], strict=True)},
                  key=lambda t: (B.MODELS.index(t[0]) if t[0] in B.MODELS else len(B.MODELS), t[1]))
    return BaseRuns(preds, sources, keys)


# =========================================================================== per-origin outcomes (matrix)
@dataclass
class PartialMatrix:
    """Running partial sums of every issued forecast, row i = origin i: ``C[i, j]`` = sum of x over bars
    origin+1 .. origin+1+j, accumulated in order exactly like ``Forecast.partial`` (NaN beyond ``g[i]``, the number
    of valid bars before the first missing bar / the end of the series). Rows are non-decreasing in j."""

    C: np.ndarray            # (m, H)
    g: np.ndarray            # (m,) valid bars before a gap or the series end
    gap: np.ndarray          # (m,) a NaN bar lies inside the window
    tail: np.ndarray         # (m,) the window runs past the end of the series (and no gap before it)
    horizon: int


def partial_matrix(x: np.ndarray, origins: np.ndarray, horizon: int) -> PartialMatrix:
    x = np.asarray(x, dtype=float)
    origins = np.asarray(origins, dtype=np.int64)
    m, H = origins.size, int(horizon)
    C = np.full((m, H), np.nan)
    g = np.zeros(m, dtype=np.int64)
    gap = np.zeros(m, dtype=bool)
    tail = np.zeros(m, dtype=bool)
    n = x.size
    for i, o in enumerate(origins):
        seg = x[o + 1: o + 1 + H]
        nan = np.flatnonzero(np.isnan(seg))
        if nan.size:
            gi = int(nan[0])
            gap[i] = True
        else:
            gi = seg.size
            tail[i] = seg.size < H
        g[i] = gi
        if gi:
            C[i, :gi] = np.cumsum(seg[:gi])
    return PartialMatrix(C, g, gap, tail, H)


def outcome_table(pm: PartialMatrix, origins: np.ndarray, base_log_upper: np.ndarray, log_upper: np.ndarray,
                  theta: np.ndarray | None = None, correction: np.ndarray | None = None) -> pd.DataFrame:
    """Per-forecast outcome of frozen bounds ``log_upper`` at ``origins``: the table that
    ``evf.metrics.forecast_table`` builds from a calibrator run, reproduced from the bars alone.

    A forecast is a confirmed miss at the first bar where the running partial sum exceeds the bound (strict >);
    at the end of its window it resolves with ``err = 1{confirmed}`` (``y`` = the full sum); a missing bar inside the
    window resolves a confirmed miss as ``err = 1`` with ``y`` unknown and voids an unconfirmed forecast; a window
    running past the end of the series closes the same way (``tail``). Bit-identical to ``EarlyFeedbackCalibrator``
    (same in-order float sums; tested)."""
    origins = np.asarray(origins, dtype=np.int64)
    lu = np.asarray(log_upper, dtype=float)
    if np.isnan(lu).any():
        raise ValueError("log_upper contains NaN: a bound must be a number or +-inf")
    m, H = origins.size, pm.horizon
    u = np.exp(np.minimum(lu, 700.0))
    idx = (pm.C <= u[:, None]).sum(axis=1)                 # first j with partial > u (NaN compares False)
    detect = idx < pm.g
    complete = ~pm.gap & ~pm.tail
    err = np.full(m, np.nan)
    void = np.zeros(m, dtype=bool)
    err[complete] = detect[complete].astype(float)
    cert = ~complete & detect                               # confirmed before a gap / before the end of the series
    err[cert] = 1.0
    void[~complete & ~detect] = True
    y = np.full(m, np.nan)
    last = np.where(pm.g > 0, pm.g - 1, 0)
    full_sum = pm.C[np.arange(m), last]
    y[complete] = full_sum[complete]
    y_known = ~cert                                         # False only for a certain miss with unknown Y
    partial = np.where(pm.g > 0, full_sum, 0.0)
    detect_bar = np.where(detect, origins + 1 + idx, np.nan).astype(float)
    k = np.zeros(m) if theta is None else np.asarray(theta, dtype=float)
    c = np.zeros(m) if correction is None else np.asarray(correction, dtype=float)
    return pd.DataFrame({
        "idx": np.arange(m, dtype=np.int64), "issue_bar": origins, "end_bar": origins + H,
        "base_log_upper": np.asarray(base_log_upper, dtype=float), "theta": k, "correction": c, "log_upper": lu,
        "y": y, "err": err, "void": void, "y_known": y_known, "detect_bar": detect_bar,
        "tail": pm.tail & ~detect, "partial": partial, "miss_known": detect})


# ================================================================================================ events
def thin_events(bars, min_separation: int) -> np.ndarray:
    """Greedy separation (as ``evf.metrics.shift_events``): keep the earliest bar, drop later ones closer than
    ``min_separation`` bars to the previous KEPT one."""
    out: list[int] = []
    last = -np.inf
    for d in np.asarray(bars, dtype=np.int64):
        if d - last >= min_separation:
            out.append(int(d))
            last = d
    return np.asarray(out, dtype=np.int64)


def trailing_ratio_parts(x, bars_per_day: int, median_days: int) -> tuple[np.ndarray, np.ndarray]:
    """(rv, ref) of ``evf.metrics.shift_events``: trailing-24h RV (NaN if any bar is missing) and the median of that
    series over the ``median_days`` days ending one day before the current window."""
    bpd = int(bars_per_day)
    s = pd.Series(np.asarray(x, dtype=float))
    rv = s.rolling(bpd, min_periods=bpd).sum()
    ref = rv.shift(bpd).rolling(median_days * bpd, min_periods=median_days * bpd).median()
    return rv.to_numpy(dtype=float), ref.to_numpy(dtype=float)


def _forward_parts(x, forward_bars: int, bars_per_day: int, median_days: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(forward ratio, trailing ratio, reference) per bar: RV over (k, k + forward_bars] / ref[k], the protocol's
    trailing-24h ratio rv[k] / ref[k], and ref[k]. EVALUATION ONLY: the forward ratio uses bars after k."""
    xs = pd.Series(np.asarray(x, dtype=float))
    rv, ref = trailing_ratio_parts(x, bars_per_day, median_days)
    fwd = xs.rolling(int(forward_bars), min_periods=int(forward_bars)).sum().shift(-int(forward_bars))
    with np.errstate(divide="ignore", invalid="ignore"):
        return fwd.to_numpy(dtype=float) / ref, rv / ref, ref


def forward_up_events(x, k_mult: float, forward_bars: int = 288, bars_per_day: int = 288, median_days: int = 30,
                      min_separation: int = 864, with_flags: bool = False):
    """EVALUATION-ONLY upward events with look-ahead (ADR-005): bars k with RV over (k, k + forward_bars] divided by
    the protocol reference ``ref[k]`` above ``k_mult`` AND the trailing-24h ratio at k at most ``k_mult`` (the burst
    has not shown up in the trailing window yet); events closer than ``min_separation`` bars are dropped, the
    earliest kept. NaN where the forward window has a missing bar or runs past the series. The label is applied
    identically to every method and never seen by a calibrator, so it is admissible for conditional metrics. Equals
    ``scripts/event_definition_sweep.py`` (fwd24h) bar for bar (tested).

    With ``with_flags`` returns (bars, max_bar_share): the share of the forward-window RV carried by its largest
    5-minute increment (an event whose share exceeds one half is driven by a single bar; ADR-005 risk: 39% of the real
    k = 4 events in the sweep were; the sweep's own definition is not recorded, this one is documented here)."""
    f_ratio, t_ratio, ref = _forward_parts(x, forward_bars, bars_per_day, median_days)
    ok = ~np.isnan(f_ratio) & ~np.isnan(t_ratio) & (f_ratio > k_mult) & (t_ratio <= k_mult)
    bars = thin_events(np.flatnonzero(ok), min_separation)
    if not with_flags:
        return bars
    xa = np.asarray(x, dtype=float)
    share = np.zeros(bars.size)
    for i, b in enumerate(bars):
        w = xa[b + 1: b + 1 + forward_bars]
        share[i] = np.nanmax(w) / np.nansum(w)
    return bars, share


def event_sets_for_symbol(x, ev_cfg: Mapping, L: int, stride: int, first_bar: int
                          ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Event sets of one symbol on ALL its bars (train + val; the detectors use past bars only except the
    evaluation-only forward label), kept from ``first_bar`` (the first val origin position) on.

    Returns ({tag: events with columns bar, kind}, down events of ``events.down_set``). Tags ``expost_k<k>`` (both
    kinds; ``evf.metrics.shift_events`` with min separation L x stride), ``fwd<h>h_k<k>`` (up only; the frame also
    carries ``max_bar_share`` and ``single_bar``) and, for k in ``events.multibar_k``, ``fwd<h>h_k<k>_mb``: the same events without the
    single-bar-driven ones (the ADR-005 sensitivity)."""
    bpd = 24 * 60 // 5
    md = int(ev_cfg.get("median_days", 30))
    sep = int(ev_cfg.get("min_separation_bars", L * stride))
    sets: dict[str, pd.DataFrame] = {}
    for k in ev_cfg.get("expost_k", [2, 3]):
        ev = M.shift_events(x, bpd, float(k), median_days=md, min_separation=sep)
        sets[f"expost_k{float(k):g}"] = ev[["bar", "kind"]]
    fb = int(ev_cfg.get("forward_bars", 288))
    hours = fb * 5 // 60
    mb = {float(k) for k in ev_cfg.get("multibar_k", [])}
    for k in ev_cfg.get("forward_k", [4, 3]):
        bars, share = forward_up_events(x, float(k), fb, bpd, md, sep, with_flags=True)
        fr = pd.DataFrame({"bar": bars, "kind": ["up"] * bars.size, "max_bar_share": share,
                           "single_bar": share > float(ev_cfg.get("single_bar_share", 0.5))})
        sets[f"fwd{hours}h_k{float(k):g}"] = fr
        if float(k) in mb:
            sets[f"fwd{hours}h_k{float(k):g}_mb"] = fr[~fr["single_bar"]].reset_index(drop=True)
    sets = {t: ev[ev["bar"] >= first_bar].reset_index(drop=True) for t, ev in sets.items()}
    down_tag = ev_cfg.get("down_set", "expost_k2")
    down = sets.get(down_tag, pd.DataFrame({"bar": [], "kind": []}))
    down = down[down["kind"] == "down"].reset_index(drop=True)
    return sets, down


def event_clusters(bars, max_gap: int) -> np.ndarray:
    """Cluster id of every event bar (any symbol): bars sorted, a new cluster starts wherever the gap to the
    previous bar exceeds ``max_gap`` (ADR-005: events of either asset within 864 bars form one cluster)."""
    b = np.asarray(bars, dtype=np.int64)
    if b.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(b, kind="stable")
    sb = b[order]
    cid = np.concatenate([[0], np.cumsum(np.diff(sb) > max_gap)])
    out = np.empty(b.size, dtype=np.int64)
    out[order] = cid
    return out


# ================================================================================ regimes and D6' reference
def rv_tercile_labels(rv24, mask) -> np.ndarray:
    """Regime label per origin: tercile of log(trailing-24h RV) among the rows with ``mask`` (the validation origins
    with finite features, independent of the base): 'calm' (bottom third), 'mid', 'high'; 'other' off the mask.
    An evaluation label (hindsight terciles), identical for every method."""
    rv24 = np.asarray(rv24, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(rv24) & (rv24 > 0)
    out = np.full(rv24.shape[0], "other", dtype=object)
    if mask.sum() < 3:
        return out
    r = np.log(rv24[mask])
    q1, q2 = np.quantile(r, [1.0 / 3.0, 2.0 / 3.0])
    lab = np.where(r <= q1, "calm", np.where(r <= q2, "mid", "high"))
    out[mask] = lab
    return out


def hindsight_offsets(base_log, log_y, regime, alpha: float, segments: Sequence[str] = REGIME_NAMES) -> pd.DataFrame:
    """D6' reference: per regime (and 'all') the HINDSIGHT-optimal constant offset ``delta*`` added to the base bound,
    the empirical (1 - alpha) quantile ('higher', so the in-sample exceedance is at most alpha) of
    ``s = log Y - b`` over the rows with known Y. Inputs are the evaluation rows. An arm's D6' excess width in a
    regime is ``mean(log u - b - delta*)`` over its rows there."""
    b = np.asarray(base_log, dtype=float)
    ly = np.asarray(log_y, dtype=float)
    reg = np.asarray(regime).astype(str)
    s = ly - b
    ok = np.isfinite(s)
    rows = []
    for seg in ("all", *segments):
        m = ok if seg == "all" else ok & (reg == seg)
        if m.any():
            d = float(np.quantile(s[m], 1.0 - alpha, method="higher"))
            rows.append({"segment": seg, "n": int(m.sum()), "delta_star": d, "exceedance": float(np.mean(s[m] > d))})
    return pd.DataFrame(rows, columns=["segment", "n", "delta_star", "exceedance"]).set_index("segment")


# ================================================================ block bootstrap in run-length form (D5)
@dataclass
class BlockRuns:
    """A stationary-bootstrap index array ``idx`` (n_boot, n) in run-length form: bootstrap row ``row[r]`` contains
    the circular run of ``length[r]`` consecutive positions starting at ``start[r]``. Sums of any per-position
    vector over every resample cost O(runs), not O(n_boot x n)."""

    n: int
    n_boot: int
    row: np.ndarray
    start: np.ndarray
    length: np.ndarray

    def sums(self, v) -> np.ndarray:
        """Sum of ``v`` (length n, non-finite entries counted as 0) over each of the n_boot resamples."""
        v = np.where(np.isfinite(v), v, 0.0)
        cs = np.concatenate([[0.0], np.cumsum(np.concatenate([v, v]))])
        return np.bincount(self.row, weights=cs[self.start + self.length] - cs[self.start], minlength=self.n_boot)


def compress_block_bootstrap(idx: np.ndarray) -> BlockRuns:
    """Run-length form of a stationary-bootstrap index array: a new run starts wherever a row's next index is not
    the circular successor of the previous one. Splitting a longer block into two runs changes nothing (the sum
    over a resample depends on the multiset of positions only)."""
    idx = np.asarray(idx)
    n_boot, n = idx.shape
    new = np.ones((n_boot, n), dtype=bool)
    new[:, 1:] = idx[:, 1:] != (idx[:, :-1] + 1) % n
    flat = np.flatnonzero(new.ravel())
    start = idx.ravel()[flat]
    length = np.diff(np.append(flat, n_boot * n))
    return BlockRuns(int(n), int(n_boot), flat // n, start.astype(np.int64), length.astype(np.int64))


def _forward_mean(v: np.ndarray, L: int) -> np.ndarray:
    """m_j = mean of v over origins j+1 .. j+L (NaN entries skipped; NaN if the window is incomplete or empty)."""
    n = v.shape[0]
    fin = ~np.isnan(v)
    cs = np.concatenate([[0.0], np.cumsum(np.where(fin, v, 0.0))])
    ck = np.concatenate([[0.0], np.cumsum(fin)])
    j = np.arange(n)
    hi = j + 1 + L
    ok = hi <= n
    hi_c = np.minimum(hi, n)
    num, den = cs[hi_c] - cs[j + 1], ck[hi_c] - ck[j + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (den > 0), num / np.maximum(den, 1), np.nan)


def d5_shared(fc: pd.DataFrame, L: int, runs: BlockRuns | None, ci_level: float = 0.95) -> dict:
    """D5 (``evf.metrics.d5_paired_conditional_miss``) with a bootstrap shared by every arm of the panel.

    The point estimates are exactly those of ``d5_paired_conditional_miss``. The resampling unit is the ORIGIN
    POSITION of the panel's evaluation table (the first n - L positions, the same grid for every arm whatever its
    void pattern): ``runs`` is one stationary-bootstrap draw over n - L positions, compressed by
    :func:`compress_block_bootstrap`, and an arm's ineligible positions simply carry zero weight. Returns the keys of
    ``d5_paired_conditional_miss`` that the summary uses (diff, diff_lo, diff_hi, cf_diff, cf_diff_lo, cf_diff_hi,
    n_pos, n_zero, n_eligible, miss_given_pos, miss_given_zero)."""
    f = fc.sort_values("issue_bar", kind="stable").reset_index(drop=True)
    n = len(f)
    v = (~f["void"].to_numpy(dtype=bool)) & ~np.isnan(f["err"].to_numpy(dtype=float))
    err = np.where(v, f["err"].to_numpy(dtype=float), np.nan)
    c = f["correction"].to_numpy(dtype=float)
    y = f["y"].to_numpy(dtype=float) if "y" in f.columns else np.full(n, np.nan)
    yk = f["y_known"].to_numpy(dtype=bool) if "y_known" in f.columns else ~np.isnan(y)
    theta_only = np.exp(f["base_log_upper"].to_numpy(dtype=float) + f["theta"].to_numpy(dtype=float))
    cf = np.full(n, np.nan)
    known = v & yk & ~np.isnan(y)
    cf[known] = (y[known] > theta_only[known]).astype(float)
    certain = v & ~yk & (err == 1.0) & (c >= -M.EPS)
    cf[certain] = 1.0
    m_real, m_cf = _forward_mean(err, int(L)), _forward_mean(cf, int(L))
    elig = v & ~np.isnan(m_real)
    pos, zero = elig & (c > M.EPS), elig & (np.abs(c) <= M.EPS)
    out: dict[str, Any] = {"n_eligible": int(elig.sum()), "n_pos": int(pos.sum()), "n_zero": int(zero.sum())}
    q = [100 * (1 - ci_level) / 2, 100 * (1 + ci_level) / 2]

    def contrast(m, tag):
        fin = ~np.isnan(m)
        w = {"p": pos & fin, "z": zero & fin}
        mm = np.where(fin, m, 0.0)
        a1, n1, a0, n0 = mm * w["p"], w["p"].astype(float), mm * w["z"], w["z"].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            mp = a1.sum() / n1.sum() if n1.sum() > 0 else np.nan
            mz = a0.sum() / n0.sum() if n0.sum() > 0 else np.nan
        out[tag + "diff"] = float(mp - mz)
        if tag == "":
            out["miss_given_pos"], out["miss_given_zero"] = float(mp), float(mz)
        lo = hi = np.nan
        if runs is not None and runs.n <= n:
            ng = runs.n
            with np.errstate(invalid="ignore", divide="ignore"):
                n1b, n0b = runs.sums(n1[:ng]), runs.sums(n0[:ng])
                bp = np.where(n1b > 0, runs.sums(a1[:ng]) / np.where(n1b > 0, n1b, 1.0), np.nan)
                bz = np.where(n0b > 0, runs.sums(a0[:ng]) / np.where(n0b > 0, n0b, 1.0), np.nan)
            boots = bp - bz
            fb = boots[~np.isnan(boots)]
            if fb.size:
                lo, hi = (float(t) for t in np.percentile(fb, q))
        out[tag + "diff_lo"], out[tag + "diff_hi"] = lo, hi

    contrast(m_real, "")
    contrast(m_cf, "cf_")
    return out


# ================================================================================================ H1 block
H1_COLUMNS = ("n_up_events", "excess_mean", "excess_total", "excess_ref_mean", "excess_diff_vs_none",
              "excess_diff_lo", "excess_diff_hi", "excess_off_mean", "excess_diff_vs_off", "excess_diff_off_lo",
              "excess_diff_off_hi", "recover_median", "recover_frac", "recover_median_2s", "recover_frac_2s",
              "d8_n_events", "d8_excess_total", "d8_excess_prevented", "d8_n_prevented", "d8_n_caused")


def _paired_excess(ex: pd.DataFrame, ref_ex: pd.DataFrame, idx_ev: np.ndarray | None, ci_level: float,
                   min_events: int) -> tuple[float, float, float, float, np.ndarray]:
    """(reference mean excess, mean per-event difference ex - ref, CI lo, CI hi, per-event reference excess) over
    the same complete events; all NaN when the two runs do not share the event set."""
    nan = float("nan")
    if not np.array_equal(ex["event"].to_numpy(), ref_ex["event"].to_numpy()):
        return nan, nan, nan, nan, np.full(len(ex), nan)
    d = ex["excess"].to_numpy(dtype=float) - ref_ex["excess"].to_numpy(dtype=float)
    lo = hi = nan
    if idx_ev is not None and idx_ev.shape[1] == len(d):
        _, lo, hi = M.event_bootstrap_ci(d, idx_ev, ci_level, min_events=min_events)
    return (float(ref_ex["excess"].mean()), float(d.mean()), lo, hi, ref_ex["excess"].to_numpy(dtype=float))


def _excess_after(fc: pd.DataFrame, up: pd.DataFrame, L: int, alpha: float) -> pd.DataFrame:
    """``evf.metrics.excess_misses_after`` with ``on_overlap='drop'``: where origins are missing (a base without a
    bound for some hours) two events more than L x stride bars apart can have first post-event origins closer than
    L origins; the later event is dropped. The rule depends on the origin set only, so every arm of a panel keeps
    the same events."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return M.excess_misses_after(fc, up, L, alpha, on_overlap="drop")


def h1_block(fe: pd.DataFrame, ref_none: pd.DataFrame | None, ev_up: pd.DataFrame, L: int, alpha: float, W8: int,
             idx_ev: np.ndarray | None, ci_level: float, rc: Mapping, min_events: int,
             ref_off: pd.DataFrame | None = None) -> tuple[dict, pd.DataFrame]:
    """H1 statistics of one cell for one event set (the complete up events): excess misses after the events, the
    event-level paired difference vs delayed/none with its bootstrap CI (the SAME resampled events for every arm),
    the same contrast against the arm's neither-channel twin ``ref_off`` (the effect of early information given the
    window rule), D8 and the time-to-recover (one-sided headline, two-sided as ``*_2s``). Returns (columns of
    ``H1_COLUMNS``, per-event frame with the arm's excess and both references: the input of the pooled cluster
    bootstrap)."""
    up = ev_up[ev_up["kind"] == "up"].reset_index(drop=True)
    out: dict[str, Any] = {k: np.nan for k in H1_COLUMNS}
    out.update({"n_up_events": 0, "d8_n_events": 0, "d8_n_prevented": 0, "d8_n_caused": 0})
    cols = ["event", "bar", "excess", "excess_ref", "excess_off"]
    ex = _excess_after(fe, up, L, alpha) if len(up) else pd.DataFrame()
    n = len(ex)
    out["n_up_events"] = n
    events = pd.DataFrame(columns=cols)
    if n:
        out["excess_mean"], out["excess_total"] = float(ex["excess"].mean()), float(ex["excess"].sum())
        events = pd.DataFrame({"event": ex["event"].to_numpy(), "bar": ex["bar"].to_numpy(),
                               "excess": ex["excess"].to_numpy(dtype=float),
                               "excess_ref": np.nan, "excess_off": np.nan})
        if ref_none is not None:
            exr = _excess_after(ref_none, up, L, alpha)
            (out["excess_ref_mean"], out["excess_diff_vs_none"], out["excess_diff_lo"], out["excess_diff_hi"],
             events["excess_ref"]) = _paired_excess(ex, exr, idx_ev, ci_level, min_events)
        if ref_off is not None:
            exo = _excess_after(ref_off, up, L, alpha)
            (out["excess_off_mean"], out["excess_diff_vs_off"], out["excess_diff_off_lo"], out["excess_diff_off_hi"],
             events["excess_off"]) = _paired_excess(ex, exo, idx_ev, ci_level, min_events)
    if ref_none is not None and len(up):
        d8 = M.d8_excess_width_hours(fe, ref_none, up, W8)
        d8 = d8[d8["complete"]]
        out.update({"d8_n_events": len(d8), "d8_excess_total": float(d8["excess_total"].sum()),
                    "d8_excess_prevented": float(d8["excess_prevented"].sum()),
                    "d8_n_prevented": int(d8["n_prevented"].sum()), "d8_n_caused": int(d8["n_caused"].sum())})
    if len(up):
        for suffix, ts in (("", bool(rc.get("two_sided", False))), ("_2s", True)):
            tr = M.time_to_recover(fe, up, alpha, float(rc["tol"]), int(rc["window"]), two_sided=ts,
                                   max_origins=int(rc["max_origins"]))
            rec = tr["origins_to_recover"]
            out[f"recover_median{suffix}"] = float(rec.median()) if rec.notna().any() else np.nan
            out[f"recover_frac{suffix}"] = float(rec.notna().mean()) if len(tr) else np.nan
    return out, events


# ========================================================================= multi-step conformal baselines
class _ColumnSubset:
    """Mixin for ``evf.acmcp`` trackers: ``update(t)`` steps only the horizon columns in ``self.columns``.

    The packaged trackers loop over ALL columns 1..H of the error matrix; with hourly origins and a single target
    horizon h only column h is needed (columns j < h are independent of it unless the scorecaster's regression is
    on), so stepping the others would cost a factor h. The body is the port's ``update`` with the column loop
    restricted; ``tests/test_real_runner.py`` asserts that with every column selected the output equals the plain
    class bit for bit (guard against drift of the port's private ``_step_row`` / ``_next`` / ``t_last``)."""

    columns: tuple[int, ...]

    def update(self, t: int) -> None:
        if t != self._next:
            raise ValueError(f"rows must be supplied in order: expected {self._next}, got {t}")
        tr = t + 1
        if tr > self.t_last:
            raise IndexError(f"row {t} is beyond the last usable error row {self.t_last - 1}")
        for h in self.columns:
            if tr >= h:
                self._step_row(tr, h)
        self._next += 1


class AcMCPRunner(_ColumnSubset, AC.AcMCP):
    """``evf.acmcp.AcMCP`` restricted to ``columns``, with a scorecast memo and the ``ma_only`` scorecaster.

    The scorecast of row ``tr`` and horizon ``h`` depends on the error history alone (not on lr, KI or Csat), so
    ``memo`` (a dict shared by every configuration of one panel) holds each value once. ``score_mode``:
    ``'full'`` (the package: MA(h-1) mean averaged with the regression on the shorter-horizon scorecasts),
    ``'ma_only'`` (the MA(h-1) half alone: the h-step error series only, regression disabled; at h = 1 both are the
    window mean). With ``scorecast=False`` (``'off'``) the memo is unused."""

    def __init__(self, errors, means, alpha, *, columns: Sequence[int], score_mode: str = "full",
                 memo: dict | None = None, **kw):
        super().__init__(errors, means, alpha, **kw)
        self.columns = tuple(int(c) for c in columns)
        self.score_mode = score_mode
        self._memo = memo if memo is not None else {}

    def _scorecast(self, tr: int, h: int, errs: np.ndarray) -> float:
        key = (tr, h)
        if key in self._memo:
            return self._memo[key]
        if self.score_mode == "ma_only" and h > 1:
            try:
                v = float(AC.fit_ma_mean(errs, h - 1, self.ma_method).intercept)
                v = v if math.isfinite(v) else math.nan
            except (AC.ArimaFitError, np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
                self.scorecast_errors.append((tr, h, f"{type(exc).__name__}: {exc}"))
                v = math.nan
        else:
            v = super()._scorecast(tr, h, errs)
        self._memo[key] = v
        return v


class MACPRunner(_ColumnSubset, AC.MACP):
    """``evf.acmcp.MACP`` restricted to ``columns`` (see :class:`_ColumnSubset`)."""

    def __init__(self, errors, means, alpha, *, columns: Sequence[int], **kw):
        super().__init__(errors, means, alpha, **kw)
        self.columns = tuple(int(c) for c in columns)


def resolve_scorecast_mode(requested: str, h: int, have_intermediate: bool, ma_order_cap: int) -> str:
    """The scorecaster actually used. ``full`` needs the base predictions at horizons 12 j (j = 1..h) and
    ``h - 1 <= ma_order_cap`` (the MA(h-1) CSS-ML fit costs ~5 ms at order 5 and ~150 ms at order 23); ``ma_only``
    needs ``h - 1 <= ma_order_cap``; ``auto`` picks the best available; an explicit request is honoured (and fails
    loudly rather than silently degrade when its data are missing)."""
    cheap = (h - 1) <= int(ma_order_cap)
    if requested == "auto":
        if h == 1:
            return "full"
        if have_intermediate and cheap:
            return "full"
        return "ma_only" if cheap else "off"
    if requested == "full" and h > 1 and not have_intermediate:
        raise ValueError(f"scorecast=full needs base predictions at every horizon 12 j, j = 1..{h}")
    return requested


def acmcp_matrices(b_by_col: Mapping[int, np.ndarray], logy_by_col: Mapping[int, np.ndarray], h: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """ERROR and MEAN matrices of ``evf.acmcp`` for ``n`` consecutive kept origins (row clock = kept origins).

    ``b_by_col[j]`` / ``logy_by_col[j]`` (length n): the base log bound and the log label of horizon 12 j at every
    kept origin (j = h is the target horizon; shorter j are the intermediate columns, if any). Port convention
    (``initial = 1``): the forecast of origin o and column j is the one for TARGET row o + j - 1; so
    ``errors[r, j-1] = logY_j[o] - b_j[o]`` with ``o = r + 1 - j`` (known once origin o + j is reached) and
    ``means[r, j-1] = b_j[o]``. Columns not in ``b_by_col`` hold finite fillers (0) and are never stepped.
    Returns (errors (n-1, h), means (n-1+h, h))."""
    n = int(len(b_by_col[h]))
    if n < h + 2:
        raise ValueError(f"need at least h + 2 = {h + 2} kept origins, got {n}")
    errors = np.zeros((n - 1, h))
    means = np.zeros((n - 1 + h, h))
    for j, bj in b_by_col.items():
        e = np.asarray(logy_by_col[j], dtype=float) - np.asarray(bj, dtype=float)
        errors[:, j - 1] = np.nan
        errors[j - 1:, j - 1] = e[: n - j]
        means[:, j - 1] = np.nan
        means[j - 1: n - 1 + j, j - 1] = np.asarray(bj, dtype=float)
    return errors, means


def acmcp_offsets(method: str, errors: np.ndarray, means: np.ndarray, h: int, level: float, spec: BaselineSpec,
                  params: Mapping, columns: Sequence[int], score_mode: str, ki: float, memo: dict | None = None
                  ) -> tuple[np.ndarray, dict]:
    """Run one baseline over the error matrix and return the issued log offsets of the kept origins.

    ``offsets[o]`` = (bound issued at kept origin o) - b[o], o = 0 .. n-1; NaN where the tracker has not emitted yet
    (before ``ncal + h - 1`` rows) and at o = 0 (the first origin only trains the trackers, the port issues from
    update(0) on). ``alpha = 2 (1 - level)`` so that the upper tracker targets the miss rate 1 - level."""
    n = errors.shape[0] + 1
    a2 = 2.0 * (1.0 - float(level))
    t0 = time.perf_counter()
    info: dict[str, Any] = {"method": method, "scorecaster": "", "n_scorecast_failures": 0}
    if method in ("base", "rolling"):
        off = np.zeros(n)
        if method == "rolling":
            # residual of kept origin o: s[o] = errors[o + h - 1, h - 1] (known once origin o + h is reached)
            s_all = np.full(n, np.nan)
            s_all[: n - h] = errors[h - 1: n - 1, h - 1]
            w = int(spec.window)
            off = pd.Series(s_all).shift(h).rolling(w, min_periods=min(w, 24)).quantile(
                1.0 - 0.5 * a2, interpolation="higher").to_numpy(dtype=float, copy=True)
            off[0] = np.nan
        info["seconds"] = time.perf_counter() - t0
        return off, info
    if method in ("acmcp", "mpi"):
        scorecast = (method == "acmcp") and score_mode != "off"
        m = AcMCPRunner(errors, means, [a2], columns=columns, score_mode=score_mode, memo=memo,
                        ncal=int(params["ncal"]), rolling=bool(params["rolling"]), integrate=True,
                        scorecast=scorecast, lr=float(spec.lr), Tg=float(errors.shape[0]),
                        delta=float(params["delta"]), KI=float(ki), ma_method=str(params["ma_method"]))
        m.run()
        info["scorecaster"] = ("mean" if h == 1 else score_mode) if scorecast else "off"
        info["n_scorecast_failures"] = int(m.n_scorecast_failures)
    elif method == "macp":
        m = MACPRunner(errors, means, [a2], columns=columns, gamma=float(spec.gamma), ncal=int(params["ncal"]),
                       rolling=bool(params["rolling"]))
        m.run()
    else:
        raise ValueError(f"unknown baseline {method!r}")
    up = m.upper[0]                                   # (n_rows, H): bound for target row t + h issued at origin t
    off = np.full(n, np.nan)
    rows = np.arange(0, n - 1) + h                    # origin o = t + 1 -> target row t + h = o - 1 + h
    off[1:] = up[rows[: n - 1], h - 1] - means[rows[: n - 1], h - 1]
    info["seconds"] = time.perf_counter() - t0
    return off, info


# ================================================================================================= panels
def _code(name: str) -> int:
    """Stable small integer for a name (seeds the per-panel bootstrap streams)."""
    return zlib.crc32(str(name).encode()) % 100_000


@dataclass
class RealPanel:
    """Everything the cells of one (symbol, H, level, base model + seed) share. Arrays are over the ISSUED origins
    (finite base bound), in time order."""

    symbol: str
    horizon: int
    level: float
    model: str
    seed: int
    stride: int
    x: np.ndarray                      # squared returns over bar positions, cut after the last window
    bar_min: int
    origins: np.ndarray                # positions
    b: np.ndarray                      # base log bound
    bar_id: np.ndarray
    close_time: np.ndarray             # datetime64[ns] (UTC)
    split: np.ndarray                  # 'train' | 'val'
    eval_mask: np.ndarray              # val origin with finite features (and in `common` mode a finite b for all bases)
    regime: np.ndarray                 # 'calm' | 'mid' | 'high' | 'other'
    log_y: np.ndarray                  # log label; NaN if void / unknown / not positive
    pm: PartialMatrix
    y_exact: np.ndarray                # label of complete windows, summed in bar order (NaN elsewhere)
    events: dict[str, pd.DataFrame]
    down_events: pd.DataFrame
    pred_frame: pd.DataFrame           # contract rows of this (model, seed, symbol, level), all horizons
    hind: pd.DataFrame                 # D6' hindsight offsets per regime
    info: dict = field(default_factory=dict)

    @property
    def alpha(self) -> float:
        return 1.0 - self.level

    @property
    def K(self) -> int:
        return pending_count(self.horizon, self.stride)

    @property
    def h(self) -> int:
        """AcMCP step count: hourly rows between an origin and its resolution, ceil(H / stride)."""
        return -(-self.horizon // self.stride)

    @property
    def tag(self) -> str:
        return f"{self.symbol}/H{self.horizon}/L{self.level:g}/{self.model}-s{self.seed}"


def common_origin_mask(runs: BaseRuns, table: pd.DataFrame, symbol: str, horizon: int, level: float) -> np.ndarray:
    """Bool over the rows of ``table``: the origin has a finite b for EVERY (model, seed) in ``runs`` (the
    ``eval_origins: common`` policy: all bases scored on identical origins)."""
    ok = np.ones(len(table), dtype=bool)
    bar_id = table["bar_id"].to_numpy()
    p = runs.preds
    sel = p[(p["symbol"] == symbol) & (p["horizon"] == horizon) & np.isclose(p["level"], level)]
    for model, seed in runs.keys:
        q = sel[(sel["model"] == model) & (sel["seed"] == seed)]
        good = set(q.loc[np.isfinite(q["b"]), "bar_id"].to_numpy().tolist())
        ok &= np.fromiter((b in good for b in bar_id), dtype=bool, count=bar_id.size)
    return ok


def build_panel(data: RealData, runs: BaseRuns, symbol: str, horizon: int, level: float, model: str, seed: int,
                cfg: Mapping, events_cache: dict | None = None, common_mask: np.ndarray | None = None) -> RealPanel:
    """Assemble the panel arrays: base bounds aligned to the origin table, labels, evaluation mask, regimes, events.

    An origin without a prediction row or with b NaN is not issued. ``quick_limits`` (``--quick``): the warm start
    is cut to the last ``warm_start_origins`` issued train origins and validation to its first ``max_val_origins``
    issued origins."""
    t = data.tables[symbol]
    x_full, bar_min = data.x[symbol], data.bar_min[symbol]
    stride, L = int(cfg["stride"]), int(cfg["metrics"]["L"])
    p = runs.preds
    pf = p[(p["model"] == model) & (p["seed"] == seed) & (p["symbol"] == symbol) & np.isclose(p["level"], level)]
    ph = pf[pf["horizon"] == horizon]
    if ph.empty:
        raise ValueError(f"no predictions for {symbol} H={horizon} level={level} {model} seed={seed}")
    b_map = pd.Series(ph["b"].to_numpy(dtype=float), index=ph["bar_id"].to_numpy())
    bid = t["bar_id"].to_numpy()
    b_all = b_map.reindex(bid).to_numpy(dtype=float)
    n_missing_rows = int((~np.isin(bid, ph["bar_id"].to_numpy())).sum())
    feat_ok = B.finite_feature_mask(t)
    split = t["split"].to_numpy().astype(str)
    issue = np.isfinite(b_all)
    ql = cfg.get("quick_limits") or {}
    val_regime_mask = (split == VAL) & feat_ok
    if ql.get("warm_start_origins"):
        tr_idx = np.flatnonzero(issue & (split == TRAIN))
        issue[tr_idx[: max(len(tr_idx) - int(ql["warm_start_origins"]), 0)]] = False
    if ql.get("max_val_origins"):
        v_idx = np.flatnonzero(issue & (split == VAL) & feat_ok)
        if len(v_idx) > int(ql["max_val_origins"]):
            cut = bid[v_idx[int(ql["max_val_origins"]) - 1]]
            issue &= ~((split == VAL) & (bid > cut))
            val_regime_mask &= bid <= cut
    reg_all = rv_tercile_labels(t["rv_24h"].to_numpy(dtype=float), val_regime_mask)
    ev_mask_all = issue & (split == VAL) & feat_ok
    if common_mask is not None:
        ev_mask_all &= common_mask
    sel = np.flatnonzero(issue)
    origins = (bid[sel] - bar_min).astype(np.int64)
    x = x_full[: int(origins.max()) + horizon + 1]
    lab = t[f"log_y_{horizon}"].to_numpy(dtype=float)
    void = t[f"void_{horizon}"].to_numpy(dtype=bool)
    log_y_all = np.where(~void & np.isfinite(lab), lab, np.nan)
    pm = partial_matrix(x, origins, horizon)
    complete = ~pm.gap & ~pm.tail
    last = np.where(pm.g > 0, pm.g - 1, 0)
    y_exact = np.where(complete, pm.C[np.arange(origins.size), last], np.nan)
    first_val_pos = int((bid[split == VAL].min() - bar_min)) if (split == VAL).any() else 0
    first_bar = first_val_pos
    if events_cache is not None and symbol in events_cache:
        sets, down = events_cache[symbol]
    else:
        sets, down = event_sets_for_symbol(x_full, cfg["events"], L, stride, first_bar)
        if events_cache is not None:
            events_cache[symbol] = (sets, down)
    ev_eval = ev_mask_all[sel]
    reg = reg_all[sel]
    alpha = 1.0 - float(level)
    ly = log_y_all[sel]
    hind = hindsight_offsets(b_all[sel][ev_eval], ly[ev_eval], reg[ev_eval], alpha)
    info = {"n_table_origins": int(len(t)), "n_issued": int(sel.size), "n_issued_train": int((split[sel] == TRAIN).sum()),
            "n_issued_val": int((split[sel] == VAL).sum()), "n_eval": int(ev_eval.sum()),
            "n_missing_prediction_rows": n_missing_rows,
            "n_val_finite_features": int(((split == VAL) & feat_ok).sum()),
            "n_eval_void": int((ev_eval & ~np.isfinite(log_y_all[sel])).sum()),
            "quick_limits": dict(ql) if ql else None}
    ct = pd.to_datetime(t["close_time"], utc=True).to_numpy()[sel]
    return RealPanel(symbol, int(horizon), float(level), model, int(seed), stride, x, bar_min, origins, b_all[sel],
                     bid[sel], ct, split[sel], ev_eval, reg, ly, pm, y_exact, sets, down, pf, hind, info)


# ================================================================================================== cells
def _finish(fc: pd.DataFrame, panel: RealPanel) -> pd.DataFrame:
    """Add the panel columns (exact y, bar_id, split, close_time, regime, in_eval) to a per-forecast table."""
    fc = fc.copy()
    ok = fc["y"].notna().to_numpy() & np.isfinite(panel.y_exact)
    fc.loc[ok, "y"] = panel.y_exact[ok]
    fc["bar_id"] = panel.bar_id
    fc["split"] = panel.split
    fc["close_time"] = panel.close_time
    fc["regime"] = panel.regime
    fc["in_eval"] = panel.eval_mask
    return fc


def run_calibrator_cell(panel: RealPanel, spec: R.CalibratorSpec) -> R.RunResult:
    """One calibrator configuration through the whole series (train then val, one uninterrupted state)."""
    rr = R.run_calibrator(panel.x, panel.origins, panel.b, spec, panel.alpha, panel.horizon, panel.stride,
                          regime=panel.regime, eval_mask=panel.eval_mask)
    return R.RunResult(_finish(rr.fc, panel), rr.theta_final, rr.seconds)


@dataclass
class BaselineContext:
    """Per-panel data shared by every baseline configuration."""

    mode: str                                   # resolved scorecaster: full | ma_only | off
    columns: tuple[int, ...]
    kept: np.ndarray                            # bool over issued origins
    errors: np.ndarray
    means: np.ndarray
    ki_base: float                              # max |e| over the finite TRAIN errors of the target column
    memo: dict
    n_kept: int
    h: int
    inter: dict                                 # j -> (b_j, logy_j) over issued origins (full mode), else {}


def baseline_context(panel: RealPanel, bl_cfg: Mapping) -> BaselineContext:
    """Resolve the scorecaster, select the kept origins and build the AcMCP error / mean matrices of the panel."""
    h = panel.h
    need = [12 * j for j in range(1, h)]
    have = panel.pred_frame["horizon"].unique().tolist()
    have_inter = all(hh in have for hh in need)
    mode = resolve_scorecast_mode(str(bl_cfg["scorecast"]), h, have_inter, int(bl_cfg["ma_order_cap"]))
    kept = np.isfinite(panel.log_y)
    inter: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if mode == "full" and h > 1:
        bid = panel.bar_id
        for j in range(1, h):
            pj = panel.pred_frame[panel.pred_frame["horizon"] == 12 * j]
            bj = pd.Series(pj["b"].to_numpy(dtype=float), index=pj["bar_id"].to_numpy()).reindex(bid).to_numpy(dtype=float)
            pmj = partial_matrix(panel.x, panel.origins, 12 * j)
            comp = ~pmj.gap & ~pmj.tail
            lastj = np.where(pmj.g > 0, pmj.g - 1, 0)
            sj = np.where(comp, pmj.C[np.arange(panel.origins.size), lastj], np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                lyj = np.where(sj > 0, np.log(sj), np.nan)
            inter[j] = (bj, lyj)
            kept &= np.isfinite(bj) & np.isfinite(lyj)
    columns = tuple(range(1, h + 1)) if mode == "full" else (h,)
    kidx = np.flatnonzero(kept)
    if kidx.size < h + 12:
        raise ValueError(f"{panel.tag}: only {kidx.size} kept origins for the baselines")
    b_by, ly_by = {h: panel.b[kidx]}, {h: panel.log_y[kidx]}
    for j, (bj, lyj) in inter.items():
        b_by[j], ly_by[j] = bj[kidx], lyj[kidx]
    errors, means = acmcp_matrices(b_by, ly_by, h)
    e_h = ly_by[h] - b_by[h]
    train_e = e_h[panel.split[kidx] == TRAIN]
    train_e = train_e[np.isfinite(train_e)]
    ki_base = float(np.max(np.abs(train_e))) if train_e.size else float(np.max(np.abs(e_h)))
    return BaselineContext(mode, columns, kept, errors, means, ki_base, {}, int(kidx.size), h, inter)


def run_baseline_cell(panel: RealPanel, bspec: BaselineSpec, bctx: BaselineContext, bl_cfg: Mapping
                      ) -> tuple[pd.DataFrame, dict]:
    """One baseline configuration: offsets of the kept origins from the packaged tracker, the offset in force at
    the other issued origins, bounds ``b + offset``, outcomes from the bars (:func:`outcome_table`)."""
    t0 = time.perf_counter()
    kidx = np.flatnonzero(bctx.kept)
    off_k, info = acmcp_offsets(bspec.method, bctx.errors, bctx.means, bctx.h, panel.level, bspec, bl_cfg,
                                bctx.columns, bctx.mode, bspec.ki_scale * bctx.ki_base, bctx.memo)
    if bspec.method == "base":
        off_k = np.zeros_like(off_k)
    off = np.full(panel.origins.size, np.nan)
    off[kidx] = off_k
    off = pd.Series(off).ffill().fillna(0.0).to_numpy()           # offset in force; no update at undefined origins
    log_u = panel.b + off
    fc = outcome_table(panel.pm, panel.origins, panel.b, log_u, theta=off)
    fc["regime"] = panel.regime
    fc = _finish(fc, panel)
    info["n_burnin_origins"] = int(np.isnan(off_k).sum())
    info["n_kept"] = int(kidx.size)
    info["seconds_total"] = time.perf_counter() - t0
    return fc, info


# ============================================================================================== summaries
SEGMENTS = ("all", "calm", "mid", "high", "post_up", "post_down")
SLIM_EXTRA = ("regime",)


def slim_eval(fc: pd.DataFrame) -> pd.DataFrame:
    """Evaluation rows with the columns the paired metrics need from a reference run."""
    return fc[fc["in_eval"].to_numpy(dtype=bool)][list(M.REQUIRED_COLUMNS) + list(SLIM_EXTRA)].reset_index(drop=True)


def _seg_value(df: pd.DataFrame, seg: str, col: str) -> float:
    return float(df.loc[seg, col]) if seg in df.index and col in df.columns else float("nan")


def make_context(panel: RealPanel, cfg: Mapping) -> dict:
    """Panel-level objects shared by every cell: the event sets restricted to the evaluation period, one event
    resample per set (the same resampled events for every arm), and one block-bootstrap draw over the evaluation
    origins for D5 (the same blocks for every arm)."""
    mcfg = cfg["metrics"]
    L = int(mcfg["L"])
    boot = mcfg["bootstrap"]
    n_boot, ci_level = int(boot["n_boot"]), float(boot["ci_level"])
    min_events = int(mcfg.get("min_events_for_ci", 5))
    ev_pos = panel.origins[panel.eval_mask]
    n_eval = int(ev_pos.size)
    first = int(ev_pos[0]) if n_eval else 0
    events = {t: ev[ev["bar"] >= first].reset_index(drop=True) for t, ev in panel.events.items()}
    down = panel.down_events[panel.down_events["bar"] >= first].reset_index(drop=True)
    probe = pd.DataFrame({"issue_bar": ev_pos, "end_bar": ev_pos + panel.horizon, "void": False, "y": 1.0,
                          "y_known": True})
    for col in ("base_log_upper", "theta", "correction", "log_upper", "err"):
        probe[col] = 0.0
    code = [int(cfg.get("seed", 0)), _code(panel.symbol), panel.horizon, round(panel.level * 1000),
            _code(panel.model), panel.seed]
    rng_ev = np.random.default_rng([STREAM_EVENT_BOOT, *code])
    idx_ev: dict[str, np.ndarray | None] = {}
    n_complete: dict[str, int] = {}
    n_all: dict[str, int] = {}
    for tag, ev in events.items():
        up = ev[ev["kind"] == "up"]
        n_all[tag] = int(len(up))
        n = 0
        if len(up) and n_eval:
            n = len(_excess_after(probe, up, L, 0.0))
        n_complete[tag] = n
        idx_ev[tag] = M.event_bootstrap_indices(n, n_boot, rng_ev) if n >= min_events else None
    n_g = n_eval - L
    runs = None
    if n_g >= 2:
        rng_eval = np.random.default_rng([STREAM_EVAL_BOOT, *code])
        runs = compress_block_bootstrap(
            M.stationary_block_bootstrap_indices(n_g, min(int(boot["block"]), n_g), n_boot, rng_eval))
    n_single = {t: int(ev["single_bar"].sum()) for t, ev in events.items() if "single_bar" in ev.columns}
    return {"events": events, "down": down, "idx_ev": idx_ev, "runs": runs, "ci_level": ci_level, "L": L,
            "mcfg": mcfg, "n_eval": n_eval, "n_complete_events": n_complete, "n_events": n_all,
            "n_single_bar_events": n_single, "primary": str(cfg["events"]["primary"]), "min_events": min_events}


def summarize_cell(fc: pd.DataFrame, panel: RealPanel, ctx: Mapping, *, has_window: bool, cmax: float,
                   eta: float, window_d8: int, ref_none: pd.DataFrame | None, ref_resolved: pd.DataFrame | None,
                   ref_off: pd.DataFrame | None, theta_final: float | None
                   ) -> tuple[dict[str, Any], list[tuple[str, pd.DataFrame]]]:
    """All per-cell scalars of summary.csv on the evaluation rows (Lemma 1 on every forecast of a calibrator run),
    and the per-event frames (event set, frame) behind the H1 columns.

    Columns follow ``scripts/sim_study.py`` (headline, D1, D3, D4, D5, D8, lead times, the H1 block per event set
    with suffix ``_<set>``; the unsuffixed H1 columns copy ``events.primary``) plus D6' (``d6p_*``: mean excess log
    width over the hindsight-optimal constant offset of the regime), D9 (``d9_*``) and ``n_eval``."""
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # infinite bounds (MACP) give inf - inf in std / means
        return _summarize_cell(fc, panel, ctx, has_window=has_window, cmax=cmax, eta=eta, window_d8=window_d8,
                               ref_none=ref_none, ref_resolved=ref_resolved, ref_off=ref_off, theta_final=theta_final)


def _summarize_cell(fc, panel, ctx, *, has_window, cmax, eta, window_d8, ref_none, ref_resolved, ref_off,
                    theta_final):
    t_cell = time.perf_counter()
    alpha, L = panel.alpha, int(ctx["L"])
    fe = fc[fc["in_eval"].to_numpy(dtype=bool)].reset_index(drop=True)
    row: dict[str, Any] = {}
    row.update(M.headline(fe, alpha, cmax=cmax))
    row.pop("alpha", None)
    row["n_eval"] = int(len(fe))
    lw = fe["log_upper"].to_numpy(dtype=float)
    vv = (~fe["void"].to_numpy(dtype=bool)) & ~np.isnan(fe["err"].to_numpy(dtype=float))
    # MACP issues +inf when its alpha_t falls to 1/(n+1) (ACI's empty set), the saturated integrator of AcMCP / MPI can
    # hit -inf / +inf (tan clamp); an infinite bound has an infinite log score, so the criterion rejects the cell
    row["n_inf_bound"] = int((vv & np.isposinf(lw)).sum())
    row["n_neginf_bound"] = int((vv & np.isneginf(lw)).sum())
    row["mean_log_width_finite"] = float(np.mean(lw[vv & np.isfinite(lw)])) if (vv & np.isfinite(lw)).any() else np.nan
    d1 = M.d1_c_profile(fe, cmax)
    for seg in ("all", "calm"):
        for col in ("p_pos", "p_neg", "p_zero", "p_cap", "mean_c"):
            row[f"d1_{seg}_{col}"] = _seg_value(d1, seg, col)
    d3 = M.d3_theta_by_regime(fe, ref_resolved)
    for seg in ("all", "calm", "mid", "high"):
        row[f"d3_{seg}_theta"] = _seg_value(d3, seg, "theta_mean")
        row[f"d3_{seg}_theta_diff"] = _seg_value(d3, seg, "theta_diff")
    down = ctx["down"][["bar", "kind"]]
    primary = ctx["primary"] if ctx["primary"] in ctx["events"] else next(iter(ctx["events"]))
    for tag, ev in ctx["events"].items():
        up = ev[ev["kind"] == "up"][["bar", "kind"]]
        d4t = M.d4_conditional(fe, L, pd.concat([up, down], ignore_index=True), ref_none)
        if tag == primary:
            for seg in ("all", "calm", "mid", "high", "post_down"):
                row[f"d4_{seg}_n"] = int(d4t.loc[seg, "n"]) if seg in d4t.index else 0
                row[f"d4_{seg}_exc"] = _seg_value(d4t, seg, "exceedance")
                row[f"d4_{seg}_width"] = _seg_value(d4t, seg, "mean_log_width")
                row[f"d4_{seg}_exc_ref"] = _seg_value(d4t, seg, "exceedance_ref")
                row[f"d4_{seg}_width_excess"] = _seg_value(d4t, seg, "width_excess")
        row[f"d4_post_up_n_{tag}"] = int(d4t.loc["post_up", "n"]) if "post_up" in d4t.index else 0
        for col, name in (("exceedance", "exc"), ("mean_log_width", "width"), ("exceedance_ref", "exc_ref"),
                          ("width_excess", "width_excess")):
            row[f"d4_post_up_{name}_{tag}"] = _seg_value(d4t, "post_up", col)
            if tag == primary:
                row[f"d4_post_up_{name}"] = row[f"d4_post_up_{name}_{tag}"]
        if tag == primary:
            row["d4_post_up_n"] = row[f"d4_post_up_n_{tag}"]
    # D5: window arms only, bootstrap shared by every arm of the panel
    nan = float("nan")
    row.update({"d5_diff": nan, "d5_diff_lo": nan, "d5_diff_hi": nan, "d5_cf_diff": nan, "d5_cf_diff_lo": nan,
                "d5_cf_diff_hi": nan, "d5_n_pos": 0, "d5_n_zero": 0, "d5_n_eligible": 0, "d5_ci_shared": False})
    t_d5 = time.perf_counter()
    if has_window and len(fe) > L + 1:
        d5 = d5_shared(fe, L, ctx["runs"], ctx["ci_level"])
        row.update({f"d5_{k}": float(d5[k]) for k in ("diff", "diff_lo", "diff_hi", "cf_diff", "cf_diff_lo",
                                                      "cf_diff_hi")})
        row.update({"d5_n_pos": int(d5["n_pos"]), "d5_n_zero": int(d5["n_zero"]),
                    "d5_n_eligible": int(d5["n_eligible"]), "d5_ci_shared": ctx["runs"] is not None})
    row["seconds_d5"] = time.perf_counter() - t_d5
    # D6': excess log width over the hindsight-optimal constant offset of the regime (reference = base + delta*)
    v = (~fe["void"].to_numpy(dtype=bool)) & ~np.isnan(fe["err"].to_numpy(dtype=float))
    excess = fe["log_upper"].to_numpy(dtype=float) - fe["base_log_upper"].to_numpy(dtype=float)
    reg = fe["regime"].to_numpy().astype(str)
    for seg in ("all", *REGIME_NAMES):
        m = v if seg == "all" else v & (reg == seg)
        dstar = float(panel.hind.loc[seg, "delta_star"]) if seg in panel.hind.index else nan
        row[f"d6p_{seg}_excess"] = float(np.mean(excess[m] - dstar)) if m.any() and np.isfinite(dstar) else nan
        row[f"d6p_{seg}_delta_star"] = dstar
        row[f"d6p_{seg}_offset"] = float(np.mean(excess[m])) if m.any() else nan
    d9 = M.d9_null_stats(fe, ref_none)
    row.update({"d9_mean_c": d9["mean_c"], "d9_p_cpos": d9["p_cpos"], "d9_width_diff": d9["width_diff"]})
    lt = M.lead_times(fe).astype(float)
    qs = np.percentile(lt, [10, 50, 90]) if lt.size else (nan, nan, nan)
    row.update({"lead_bars_q10": float(qs[0]), "lead_bars_q50": float(qs[1]), "lead_bars_q90": float(qs[2])})
    # H1 per event set
    blocks, events_out = {}, []
    for tag, ev in ctx["events"].items():
        blk, evdf = h1_block(fe, ref_none, ev, L, alpha, window_d8, ctx["idx_ev"].get(tag), ctx["ci_level"],
                             ctx["mcfg"]["recover"], ctx["min_events"], ref_off=ref_off)
        blocks[tag] = blk
        if len(evdf):
            events_out.append((tag, evdf))
    for tag, blk in blocks.items():
        row.update({f"{k}_{tag}": val for k, val in blk.items()})
    row.update(blocks[primary])
    row["h1_event_set"] = primary
    if theta_final is not None:                         # Lemma 1 gate: every forecast of the run, B and C post hoc
        row.update(R.lemma1_check(fc, alpha, eta, panel.K, theta_final))
        row["theta_final"] = theta_final
    row["seconds_metrics"] = time.perf_counter() - t_cell
    return row, events_out


def fc_rows(fc: pd.DataFrame, keys: Mapping, splits: Sequence[str]) -> pd.DataFrame:
    """Per-forecast rows of one cell in the fixed parquet column order (cell keys attached, rows of ``splits`` only)."""
    out = fc[fc["split"].isin(list(splits))].rename(columns={"correction": "correction_c"}).copy()
    for k, v in keys.items():
        if k in ("stride", "alpha", "family"):
            continue
        out[k] = v
    for col in FC_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out = out[FC_COLUMNS]
    for col in _STR_COLS:
        out[col] = out[col].astype(str)
    return out.reset_index(drop=True)


def cell_keys(panel: RealPanel, spec_key: Mapping, window: int) -> dict:
    """Cell-key columns attached to summary / forecast / event rows. ``family`` is the symbol (the cell key of
    ``scripts/select_rule.py`` is (family, base, K, level))."""
    d = {"symbol": panel.symbol, "family": panel.symbol, "base": panel.model, "seed": int(panel.seed),
         "horizon": int(panel.horizon), "stride": int(panel.stride), "K": int(panel.K), "level": float(panel.level),
         "alpha": float(panel.alpha)}
    d.update(spec_key)
    d["window"] = int(window)
    return d


# ================================================================================================== panel
EVENT_KEY_COLS = ("symbol", "horizon", "level", "base", "seed", "kind", "arm", "integrator", "correction",
                  "use_early", "eta", "window_offset", "kappa", "tau", "deadband", "cmax", "lr", "ki_scale", "gamma",
                  "cell")


def _twin(s: R.CalibratorSpec, **changes) -> R.CalibratorSpec:
    return R.CalibratorSpec(**{**s.__dict__, **changes})


def _baseline_in_headline(b: BaselineSpec, headline: Mapping) -> bool:
    sub = (headline or {}).get(b.method)
    if sub is None:
        return False
    if b.method == "macp":
        return "gamma" not in sub or b.gamma in [float(g) for g in sub["gamma"]]
    if b.method == "rolling":
        return "window" not in sub or b.window in [int(w) for w in sub["window"]]
    if b.method == "base":
        return True
    return (("lr" not in sub or b.lr in [float(v) for v in sub["lr"]])
            and ("ki_scale" not in sub or b.ki_scale in [float(v) for v in sub["ki_scale"]]))


def run_panel(job: tuple, data: RealData, runs: BaseRuns, cfg: Mapping, specs: Sequence[R.CalibratorSpec],
              bspecs: Sequence[BaselineSpec], events_cache: dict | None = None) -> dict:
    """Worker: build one panel and run every calibrator and baseline configuration on it.

    ``job`` = (symbol, horizon, level, model, seed). Returns summary rows (one per cell), per-forecast frames of the
    stored cells, per-event frames, the D2 feasibility rows, the hindsight offsets (D6'), the panel log and the
    negative-control identity checks (K = 0: delayed/X == when_known/X == when_known/X[off] bit for bit; at every K
    when_known/none[off] == delayed/none)."""
    t0 = time.perf_counter()
    symbol, H, level, model, seed = job
    common = None
    if cfg.get("eval_origins", "own") == "common":
        common = common_origin_mask(runs, data.tables[symbol], symbol, H, level)
    panel = build_panel(data, runs, symbol, int(H), float(level), model, int(seed), cfg, events_cache, common)
    t_panel = time.perf_counter() - t0
    ctx = make_context(panel, cfg)
    mcfg, store_cfg = cfg["metrics"], cfg["store"]
    store, store_splits = store_cfg.get("forecasts", "headline"), store_cfg.get("splits", [VAL])
    headline = store_cfg.get("headline", {})
    d8_none = int(mcfg["d8_window_none"])
    bl_cfg = cfg["baselines"]
    K = panel.K

    summary: list[dict] = []
    frames: list[pd.DataFrame] = []
    ev_frames: list[pd.DataFrame] = []
    twin_counts = {"k0_onoff": 0, "k0_integrator": 0, "none_off": 0}
    twin_failures: dict[str, list[str]] = {"k0_onoff": [], "k0_integrator": [], "none_off": []}
    prof = {"n_runs": 0, "calib_seconds": 0.0, "metrics_seconds": 0.0, "d5_seconds": 0.0, "baseline_seconds": 0.0,
            "panel_build_seconds": t_panel}

    def collect(row: dict, key: Mapping, events_out, label: str) -> None:
        row["cell"] = label
        summary.append(row)
        for tag, evdf in events_out:
            e = evdf.copy()
            e["event_bar_id"] = e["bar"].astype(np.int64) + panel.bar_min
            e["event_set"] = tag
            for c in EVENT_KEY_COLS:
                e[c] = row[c]
            ev_frames.append(e)

    cache: dict[R.CalibratorSpec, R.RunResult] = {}
    slim: dict[R.CalibratorSpec, pd.DataFrame] = {}

    def run(s: R.CalibratorSpec) -> R.RunResult:
        if s not in cache:
            cache[s] = run_calibrator_cell(panel, s)
            slim[s] = slim_eval(cache[s].fc)
            prof["n_runs"] += 1
            prof["calib_seconds"] += cache[s].seconds
        return cache[s]

    spec_set = set(specs)
    off_of = {s: _twin(s, integrator="when_known", use_early=False) for s in specs}
    needs_off = {off_of[s] for s in specs if off_of[s] != s and off_of[s] in spec_set}
    refs = {s.reference() for s in specs} | {s.resolved_reference() for s in specs}
    for s in sorted(refs, key=lambda q: (q.arm, q.correction, q.eta, q.window_offset, q.kappa)):
        run(s)
    bounds: dict[R.CalibratorSpec, np.ndarray] = {}
    base_rows: list[tuple[int, dict, list]] = []
    order = sorted(range(len(specs)), key=lambda i: (specs[i].use_early, i))     # twins first
    off_eval: dict[R.CalibratorSpec, pd.DataFrame] = {}
    for i in order:
        s = specs[i]
        r = run(s)
        key = cell_keys(panel, calibrator_key(s), s.window(K) if s.has_window else 0)
        ro = off_of[s]
        ref_off = off_eval.get(ro) if (ro != s and ro in spec_set) else None
        row = dict(key)
        out, evs = summarize_cell(r.fc, panel, ctx, has_window=s.has_window, cmax=s.cmax, eta=s.eta,
                                  window_d8=s.window(K) if s.has_window else d8_none, ref_none=slim[s.reference()],
                                  ref_resolved=slim[s.resolved_reference()], ref_off=ref_off,
                                  theta_final=r.theta_final)
        row.update(out)
        row.update({"seconds": r.seconds, "scorecaster": "", "acmcp_n_kept": 0})
        prof["metrics_seconds"] += row["seconds_metrics"]
        prof["d5_seconds"] += row["seconds_d5"]
        base_rows.append((i, row, evs))
        if s in needs_off:
            off_eval[s] = slim[s]
        if store == "all" or (store == "headline" and R.in_subset(s, headline)):
            frames.append(fc_rows(r.fc, key, store_splits))
        bounds[s] = r.fc["log_upper"].to_numpy()
        if s not in refs:
            del cache[s]
            slim.pop(s, None)
    for i, row, evs in sorted(base_rows, key=lambda t: t[0]):
        collect(row, row, evs, specs[i].label)
    # ---- negative-control identities (sim_runner module docstring)
    tag = panel.tag
    for s in specs:
        if s.integrator == "when_known" and s.use_early and K == 0:
            for name, t in (("k0_onoff", _twin(s, use_early=False)), ("k0_integrator", _twin(s, integrator="delayed"))):
                if t in bounds:
                    twin_counts[name] += 1
                    if not np.array_equal(bounds[s], bounds[t]):
                        twin_failures[name].append(f"{tag} {s.label} vs {t.label}")
        if s.integrator == "when_known" and not s.use_early and s.correction == "none":
            t = _twin(s, integrator="delayed", use_early=True)
            if t in bounds:
                twin_counts["none_off"] += 1
                if not np.array_equal(bounds[s], bounds[t]):
                    twin_failures["none_off"].append(f"{tag} {s.label} vs {t.label}")
    del bounds
    # ---- baselines (AcMCP, MPI, MACP): same bars, same origins, same evaluation rows
    bl_info: dict[str, Any] = {}
    if bspecs:
        ref_spec = R.CalibratorSpec("delayed", "none", float(bl_cfg["reference_eta"]))
        run(ref_spec)
        ref_slim = slim[ref_spec]
        try:
            bctx = baseline_context(panel, bl_cfg)
            bl_info.update({"mode": bctx.mode, "columns": list(bctx.columns), "n_kept": bctx.n_kept,
                            "ki_base": bctx.ki_base})
        except ValueError as exc:
            bctx = None
            bl_info["skipped"] = str(exc)
        if bctx is not None:
            for bs in bspecs:
                fc, binfo = run_baseline_cell(panel, bs, bctx, bl_cfg)
                key = cell_keys(panel, bs.key(), bs.window)
                row = dict(key)
                out, evs = summarize_cell(fc, panel, ctx, has_window=False, cmax=0.5, eta=float("nan"),
                                          window_d8=d8_none, ref_none=ref_slim, ref_resolved=ref_slim, ref_off=None,
                                          theta_final=None)
                row.update(out)
                row.update({"seconds": binfo["seconds_total"], "scorecaster": binfo["scorecaster"],
                            "acmcp_n_kept": binfo["n_kept"], "acmcp_n_burnin": binfo["n_burnin_origins"],
                            "acmcp_n_scorecast_failures": binfo["n_scorecast_failures"]})
                prof["baseline_seconds"] += binfo["seconds_total"]
                prof["metrics_seconds"] += row["seconds_metrics"]
                collect(row, key, evs, bs.label)
                if store == "all" or (store == "headline" and _baseline_in_headline(bs, store_cfg.get(
                        "headline_baselines", {}))):
                    frames.append(fc_rows(fc, key, store_splits))
    feas = []
    seen = set()
    for s in specs:
        if s.has_window:
            tau = s.tau if s.correction in R.TAU_CORRECTIONS else 0.0
            if (s.window_offset, tau) in seen:
                continue
            seen.add((s.window_offset, tau))
            d = M.d2_feasibility(K + s.window_offset, panel.alpha, tau, panel.horizon, panel.stride)
            d.update({"symbol": symbol, "level": panel.level, "window_offset": s.window_offset})
            feas.append(d)
    hind = panel.hind.reset_index().assign(symbol=symbol, horizon=panel.horizon, level=panel.level,
                                          base=model, seed=int(seed))
    info = {"symbol": symbol, "horizon": panel.horizon, "level": panel.level, "K": K, "base": model,
            "seed": int(seed), **panel.info, "n_complete_events": ctx["n_complete_events"],
            "n_events_up": ctx["n_events"], "n_single_bar_events": ctx["n_single_bar_events"], "baselines": bl_info, "n_cells": len(summary),
            "n_stored_frames": len(frames), "eval_first_bar_id": int(panel.bar_id[panel.eval_mask][0])
            if panel.eval_mask.any() else None,
            "eval_last_bar_id": int(panel.bar_id[panel.eval_mask][-1]) if panel.eval_mask.any() else None}
    prof["seconds_per_run"] = prof["calib_seconds"] / prof["n_runs"] if prof["n_runs"] else float("nan")
    return {"job": job, "summary": summary, "frames": frames,
            "events": pd.concat(ev_frames, ignore_index=True) if ev_frames else None, "feasibility": feas,
            "hindsight": hind, "panel": info, "twin_counts": twin_counts, "twin_failures": twin_failures,
            "profile": prof, "seconds": time.perf_counter() - t0}


# ============================================================================= pooled cluster-level H1
def pooled_cluster_h1(events: pd.DataFrame, cluster_gap: int, n_boot: int, ci_level: float, seed: int,
                      min_clusters: int = 5) -> pd.DataFrame:
    """Cluster-level paired bootstrap pooled over symbols (ADR-005).

    ``events``: the per-event frames of all panels (columns symbol, horizon, level, base, seed, event_set, cell,
    event_bar_id, excess, excess_ref, excess_off, plus the cell keys). Within each (horizon, level, base, seed,
    event set) the events of both symbols are chained into clusters (bar gap <= ``cluster_gap``, ADR-005: 864); the
    per-event paired differences (arm - delayed/none, arm - its use_early=False twin) are averaged within a cluster
    and the CLUSTERS are resampled, one draw per group shared by every cell, so the paired differences of all arms
    use the same resampled clusters. The CI is suppressed below ``min_clusters`` clusters; ``n_events`` and
    ``n_clusters`` are reported beside every interval."""
    cols = ["horizon", "level", "base", "seed", "event_set", "cell", "arm", "integrator", "correction", "use_early",
            "eta", "window_offset", "kappa", "tau", "deadband", "cmax", "lr", "ki_scale", "gamma", "kind",
            "n_events", "n_clusters", "excess_mean", "excess_ref_mean", "diff_vs_none", "diff_none_lo",
            "diff_none_hi", "diff_vs_off", "diff_off_lo", "diff_off_hi"]
    if events is None or len(events) == 0:
        return pd.DataFrame(columns=cols)
    out = []
    key_cols = [c for c in EVENT_KEY_COLS if c not in ("symbol", "horizon", "level", "base", "seed")]
    for (H, level, base, sd, tag), g in events.groupby(["horizon", "level", "base", "seed", "event_set"], sort=True):
        uniq = g[["symbol", "event_bar_id"]].drop_duplicates().reset_index(drop=True)
        uniq["cluster"] = event_clusters(uniq["event_bar_id"].to_numpy(), cluster_gap)
        n_cl = int(uniq["cluster"].max()) + 1
        rng = np.random.default_rng([STREAM_EVENT_BOOT + 100, int(seed), int(H), round(float(level) * 1000),
                                     _code(base), int(sd), _code(tag)])
        idx = M.event_bootstrap_indices(n_cl, n_boot, rng) if n_cl >= min_clusters else None
        gg = g.merge(uniq, on=["symbol", "event_bar_id"], how="left")
        gg["d_none"] = gg["excess"] - gg["excess_ref"]
        gg["d_off"] = gg["excess"] - gg["excess_off"]
        for cell, gc in gg.groupby("cell", sort=False):
            pc = gc.groupby("cluster")[["d_none", "d_off", "excess", "excess_ref"]].mean().reindex(range(n_cl))
            row = {"horizon": H, "level": level, "base": base, "seed": sd, "event_set": tag, "cell": cell,
                   "n_events": int(len(gc)), "n_clusters": int(pc["excess"].notna().sum()),
                   "excess_mean": float(pc["excess"].mean()), "excess_ref_mean": float(pc["excess_ref"].mean())}
            for c in key_cols:
                if c != "cell":
                    row[c] = gc[c].iloc[0]
            for name, col in (("none", "d_none"), ("off", "d_off")):
                d = pc[col].to_numpy(dtype=float)
                if idx is not None and np.isfinite(d).any():
                    m, lo, hi = M.event_bootstrap_ci(d, idx, ci_level, min_events=min_clusters)
                else:
                    m, lo, hi = (float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")), float("nan"), float("nan")
                row[f"diff_vs_{name}"], row[f"diff_{name}_lo"], row[f"diff_{name}_hi"] = m, lo, hi
            out.append(row)
    return pd.DataFrame(out)
