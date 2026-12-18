"""Classical base forecasters of the upper quantile of log Y_{k,H} (Phase 3, task 3.1): EWMA and quantile-HAR.

Target. Y_{k,H} = sum_{j=1..H} x_{k+j} is the cumulative squared 5-minute return over the window after the
hourly origin k (``evf.labels``); a base forecaster outputs ``b`` = a predicted *log upper bound* at level
``L in {0.90, 0.95}``, i.e. an estimate of the L-quantile of ``log Y_{k,H}`` given the features at k.
Everything here is a function of the features in ``data/processed/{train,val}.parquet`` at the origin
(bars with close_time <= k, by construction of ``evf.features``) plus parameters fitted on TRAIN rows only.

Base-prediction contract (shared with the TCN; ``CONTRACT_COLUMNS``). One long table, one row per
(model, horizon, level, origin): symbol, bar_id, close_time, horizon (bars), level, model, seed (0 for the
deterministic models), b, split. ``b`` is CLIPPED to ``[clip_lo_H, clip_hi_H]`` (ADR-001), where the clip
range is the (0.01%, 99.99%) quantile range of the train ``log_y_H`` widened by 1.0 on each side
(``clip_bounds``), and is NaN where the table's features are not all finite (``finite_feature_mask``: the
same rule as ``n_features_ok`` in scripts/build_dataset.py, so every base has the same origin set).

EWMA (RiskMetrics) -- ``ewma_*``.
  Derivation of the decay. RiskMetrics uses sigma2_t = lam * sigma2_{t-1} + (1 - lam) * r_{t-1}^2 on DAILY
  returns with lam = 0.94. The weight of an observation that is ``a`` calendar days old is lam^a. A 5-minute
  bar is 1/288 of a day, so the per-bar decay with the same calendar-time weights is
      lambda_5m = 0.94 ** (1/288)      (= 0.999785...; lambda_5m ** 288 = 0.94),
  and per hour lambda_1h = 0.94 ** (1/24) = lambda_5m ** 12.
  What is implemented. The table carries hourly origin features, so the EWMA runs over the hourly series
  ``rv_1h`` (sum of the 12 squared returns of the hour ending at the origin; consecutive origins are 12 bars
  apart, so the hours are non-overlapping). Using hourly rather than 5-minute observations replaces the
  within-hour weights lambda_5m^i (i = 0..11) by the flat weight of the hour; the relative weight error is at
  most 1 - lambda_5m^11 = 0.24% (``tests/test_bases.py`` compares the two on simulated bars). The estimator is
  the calendar-time EWMA with NORMALISED weights, a weighted mean of the observed hourly RVs:
      sigma2_hour(k) = sum_m lam_1h^{a_m} rv_1h(m) / sum_m lam_1h^{a_m},   a_m = (k - bar_id_m) / 12 hours,
  over all observed hours m <= k of the same symbol. Normalising makes the estimate valid from the first
  observation (no initialisation constant), skips unobserved hours (rv_1h is NaN right after an exchange
  gap) without bias, and decays across the one-day train/validation purge hole by the elapsed calendar time.
  The state is NaN until the weight sum reaches ``min_weight_frac`` of its steady-state value 1/(1-lam_1h)
  (0.75 -> 538 hours, about 22 days, the same warm-up as the HAR monthly component).
  Bound. sigma2_bar(k) = sigma2_hour(k) / 12 and b = log(H * sigma2_bar(k) * q_{H,L}), where the scalar
  multiplier q_{H,L} is the empirical (higher-interpolation) L-quantile over TRAIN rows of
  y_H / (H * sigma2_bar), one scalar per (horizon, level) pooled over both symbols. By construction the
  train exceedance of the raw base is 1 - L up to 1/n.

Quantile-HAR (QHAR) -- ``qhar_*``.
  Linear quantile regression (statsmodels ``QuantReg``, IRLS) of log Y_H on: constant; log(max(v, eps)) of
  rv_1h, rv_6h, rv_24h, rv_7d, har_d, har_w, har_m (eps = 1e-12 so the log is defined; no real value is that
  small); absret_1h; logvol_1h; one-hot hour of day (23 dummies) and day of week (6 dummies) of the issue
  time; one indicator per symbol except the first (pooled fit with a symbol shift). ``har_d`` is exactly
  ``rv_24h`` (one day, divisor 1), so its log is an exact duplicate column; duplicate columns are detected on
  the fit rows and dropped (recorded in ``QHARSpec.dropped``). Continuous columns are standardised with
  train-fit-row mean/std for conditioning (an affine re-parametrisation of the same linear model). One fit
  per (horizon, level), on train rows with finite features and a non-void finite label.

Nothing here reads a file; scripts/fit_bases.py does the I/O (sealed-path checks included).
"""
from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np
import pandas as pd

from evf.features import BARS_PER_DAY, BARS_PER_HOUR, FEATURE_COLUMNS

__all__ = [
    "CONTRACT_COLUMNS", "DETERMINISTIC_SEED", "MODELS", "BaseResult", "BaseSettings", "QHARFit", "QHARSpec",
    "apply_clip", "b_hat", "base_summary_row", "build_base_predictions", "build_qhar_spec", "clip_bounds",
    "ewma_lambda", "ewma_log_bound", "ewma_sigma2_per_bar", "ewma_sigma2_table", "finite_feature_mask",
    "fit_ewma_multipliers", "fit_qhar", "fit_row_mask", "qhar_log_bound", "qhar_matrix", "raw_exceedance",
    "safe_log", "subsample_fit_mask", "validate_contract", "validate_table",
]

MODELS: tuple[str, ...] = ("ewma", "qhar")
#: Column order of the shared base-prediction parquet (docs: module docstring).
CONTRACT_COLUMNS: tuple[str, ...] = (
    "symbol", "bar_id", "close_time", "horizon", "level", "model", "seed", "b", "split",
)
#: Value of the ``seed`` column for the deterministic bases (their parameters are fitted by exact methods).
DETERMINISTIC_SEED = 0
HOURS_PER_DAY = BARS_PER_DAY // BARS_PER_HOUR
LOG_FEATURES: tuple[str, ...] = ("rv_1h", "rv_6h", "rv_24h", "rv_7d", "har_d", "har_w", "har_m")
LEVEL_FEATURES: tuple[str, ...] = ("absret_1h", "logvol_1h")
TABLE_COLUMNS: tuple[str, ...] = ("symbol", "bar_id", "close_time", "split", *FEATURE_COLUMNS)
MIN_FIT_ROWS = 30
CONSTANT_TWIN = "<constant on the fit rows>"


@dataclass(frozen=True)
class BaseSettings:
    """Hyper-parameters of the classical bases; override through an optional ``bases:`` config section."""

    lambda_daily: float = 0.94        # RiskMetrics daily decay
    min_weight_frac: float = 0.75     # EWMA is NaN until the weight sum reaches this share of 1/(1-lam_1h)
    clip_quantile: float = 1e-4       # (0.01%, 99.99%) quantiles of train log_y_H ...
    clip_margin: float = 1.0          # ... widened by this much on each side (ADR-001)
    log_eps: float = 1e-12            # floor inside log(max(v, eps)) of the QHAR features
    qr_max_iter: int = 1000           # statsmodels QuantReg IRLS iterations
    qr_p_tol: float = 1e-6            # statsmodels QuantReg parameter tolerance

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> BaseSettings:
        """Settings from ``cfg['bases']`` (missing keys keep their defaults; unknown keys raise)."""
        section = dict((cfg or {}).get("bases") or {})
        known = {f.name for f in fields(cls)}
        unknown = set(section) - known
        if unknown:
            raise ValueError(f"unknown bases settings {sorted(unknown)}; known: {sorted(known)}")
        return cls(**section)

    def validate(self) -> None:
        if not 0.0 < self.lambda_daily < 1.0:
            raise ValueError(f"lambda_daily must lie in (0, 1), got {self.lambda_daily}")
        if not 0.0 < self.min_weight_frac < 1.0:
            raise ValueError(f"min_weight_frac must lie in (0, 1), got {self.min_weight_frac}")
        if not 0.0 < self.clip_quantile < 0.5:
            raise ValueError(f"clip_quantile must lie in (0, 0.5), got {self.clip_quantile}")
        if self.clip_margin < 0 or self.log_eps <= 0 or self.qr_max_iter < 1 or self.qr_p_tol <= 0:
            raise ValueError("clip_margin >= 0, log_eps > 0, qr_max_iter >= 1 and qr_p_tol > 0 are required")


def _lkey(level: float) -> float:
    """Dictionary key for a level (rounded so 0.9 and 0.90000000001 agree)."""
    return round(float(level), 6)


def safe_log(values: np.ndarray | pd.Series, eps: float) -> np.ndarray:
    """``log(max(v, eps))``: finite for every finite input (the "log1p-safe" transform); NaN stays NaN."""
    v = np.asarray(values, dtype=np.float64)
    return np.log(np.maximum(v, eps))


# ----------------------------------------------------------------------------------------------
# tables, masks, clipping
# ----------------------------------------------------------------------------------------------
def validate_table(table: pd.DataFrame, horizons: Sequence[int], name: str = "table") -> None:
    """Check the processed-table schema: key/feature/label columns present, ``(symbol, bar_id)`` unique."""
    need = list(TABLE_COLUMNS)
    for h in horizons:
        need += [f"void_{h}", f"log_y_{h}"]
    absent = [c for c in need if c not in table.columns]
    if absent:
        raise KeyError(f"{name} lacks columns {absent}")
    if table.duplicated(["symbol", "bar_id"]).any():
        raise ValueError(f"{name}: (symbol, bar_id) is not unique")


def finite_feature_mask(table: pd.DataFrame) -> np.ndarray:
    """True where every column of ``FEATURE_COLUMNS`` is finite (the ``n_features_ok`` rule of build_dataset)."""
    return np.isfinite(table[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)).all(axis=1)


def fit_row_mask(table: pd.DataFrame, horizon: int) -> np.ndarray:
    """Rows usable to fit a base at ``horizon``: finite features, non-void label, finite ``log_y_H``."""
    log_y = table[f"log_y_{horizon}"].to_numpy(dtype=np.float64)
    void = table[f"void_{horizon}"].to_numpy(dtype=bool)
    return finite_feature_mask(table) & ~void & np.isfinite(log_y)


def clip_bounds(train: pd.DataFrame, horizons: Sequence[int],
                settings: BaseSettings | None = None) -> dict[int, tuple[float, float]]:
    """ADR-001 clip range per horizon: (q_lo - margin, q_hi + margin), the train ``log_y_H`` quantiles.

    Computed over all non-void finite TRAIN labels of every symbol (pooled), so it is a function of train
    only; the same range is meant for every base model (EWMA, QHAR, TCN).
    """
    s = settings or BaseSettings()
    out: dict[int, tuple[float, float]] = {}
    for h in horizons:
        v = train[f"log_y_{h}"].to_numpy(dtype=np.float64)
        ok = ~train[f"void_{h}"].to_numpy(dtype=bool) & np.isfinite(v)
        if ok.sum() < MIN_FIT_ROWS:
            raise ValueError(f"horizon {h}: only {int(ok.sum())} usable train labels for the clip range")
        lo, hi = np.quantile(v[ok], [s.clip_quantile, 1.0 - s.clip_quantile])
        out[int(h)] = (float(lo - s.clip_margin), float(hi + s.clip_margin))
    return out


def apply_clip(b: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, int, int]:
    """Clip ``b`` to ``[lo, hi]``; returns ``(clipped, n_below, n_above)`` counting finite entries moved.

    NaN stays NaN. ``-inf``/``+inf`` count as below/above and are moved to the bounds.
    """
    arr = np.asarray(b, dtype=np.float64)
    below = arr < lo           # NaN compares False
    above = arr > hi
    return np.clip(arr, lo, hi), int(below.sum()), int(above.sum())


def subsample_fit_mask(table: pd.DataFrame, n_rows: int, seed: int) -> np.ndarray:
    """Seeded random subset of ``n_rows`` rows with finite features (for ``--quick`` fits); bool mask."""
    ok = np.flatnonzero(finite_feature_mask(table))
    mask = np.zeros(len(table), dtype=bool)
    if n_rows >= ok.size:
        mask[ok] = True
        return mask
    rng = np.random.default_rng(int(seed))
    mask[rng.choice(ok, size=int(n_rows), replace=False)] = True
    return mask


# ----------------------------------------------------------------------------------------------
# EWMA
# ----------------------------------------------------------------------------------------------
def ewma_lambda(lambda_daily: float, steps_per_day: int) -> float:
    """Per-step decay with the same calendar-time weights as ``lambda_daily`` per day: lam ** (1/steps)."""
    if steps_per_day < 1:
        raise ValueError("steps_per_day must be >= 1")
    return float(lambda_daily) ** (1.0 / steps_per_day)


def ewma_sigma2_per_bar(bar_id: np.ndarray, rv_1h: np.ndarray, lam_1h: float,
                        min_weight_frac: float = 0.75) -> np.ndarray:
    """Calendar-time normalised EWMA of hourly RV for ONE symbol, as a per-5-minute-bar variance.

    ``bar_id`` strictly increasing origins; ``rv_1h`` the hourly RV at each (NaN = unobserved hour, skipped).
    Returns ``sigma2_hour / 12`` (module docstring) at every row, NaN while the weight sum is below
    ``min_weight_frac / (1 - lam_1h)`` (burn-in) or before the first observation. Causal: row i uses rows
    <= i only.
    """
    ids = np.asarray(bar_id, dtype=np.int64)
    rv = np.asarray(rv_1h, dtype=np.float64)
    if ids.shape != rv.shape or ids.ndim != 1:
        raise ValueError("bar_id and rv_1h must be 1-d arrays of equal length")
    if ids.size > 1 and not np.all(np.diff(ids) > 0):
        raise ValueError("bar_id must be strictly increasing")
    if not 0.0 < lam_1h < 1.0:
        raise ValueError("lam_1h must lie in (0, 1)")
    threshold = min_weight_frac / (1.0 - lam_1h)
    out = np.full(ids.shape[0], np.nan)
    num = den = 0.0
    prev = int(ids[0]) if ids.size else 0
    for i in range(ids.shape[0]):
        if i:
            decay = lam_1h ** ((int(ids[i]) - prev) / BARS_PER_HOUR)
            num *= decay
            den *= decay
            prev = int(ids[i])
        v = rv[i]
        if math.isfinite(v):
            num += v
            den += 1.0
        if den > 0.0 and den >= threshold:
            out[i] = num / den / BARS_PER_HOUR
    return out


def ewma_sigma2_table(table: pd.DataFrame, settings: BaseSettings | None = None) -> np.ndarray:
    """Per-bar EWMA variance for every row of ``table`` (rows may be in any order; one pass per symbol).

    Pass train and val concatenated so the validation state is warm; the estimate at a row never depends on
    later rows (``tests/test_bases.py``), so train rows get the same values whether or not val is included.
    """
    s = settings or BaseSettings()
    lam = ewma_lambda(s.lambda_daily, HOURS_PER_DAY)
    out = np.full(len(table), np.nan)
    sym = table["symbol"].to_numpy()
    for name in pd.unique(sym):
        pos = np.flatnonzero(sym == name)
        order = pos[np.argsort(table["bar_id"].to_numpy()[pos], kind="stable")]
        out[order] = ewma_sigma2_per_bar(table["bar_id"].to_numpy()[order], table["rv_1h"].to_numpy()[order],
                                         lam, s.min_weight_frac)
    out[~(out > 0.0)] = np.nan          # a non-positive or non-finite variance is not a usable scale
    return out


def fit_ewma_multipliers(train: pd.DataFrame, sigma2_bar: np.ndarray, horizons: Sequence[int],
                         levels: Sequence[float], fit_mask: np.ndarray | None = None
                         ) -> dict[tuple[int, float], float]:
    """Train-calibrated scalar q_{H,L}: the L-quantile (``method='higher'``) of y_H / (H * sigma2_bar).

    Rows: finite features, finite positive ``sigma2_bar``, non-void finite label, optionally restricted by
    ``fit_mask`` (bool over the rows of ``train``). Keys are ``(horizon, round(level, 6))``.
    """
    sig = np.asarray(sigma2_bar, dtype=np.float64)
    if sig.shape[0] != len(train):
        raise ValueError("sigma2_bar must have one entry per train row")
    extra = np.ones(len(train), dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    out: dict[tuple[int, float], float] = {}
    for h in horizons:
        ok = fit_row_mask(train, h) & np.isfinite(sig) & (sig > 0) & extra
        if ok.sum() < MIN_FIT_ROWS:
            raise ValueError(f"horizon {h}: only {int(ok.sum())} usable rows to calibrate the EWMA multiplier")
        ratio = np.exp(train[f"log_y_{h}"].to_numpy(dtype=np.float64)[ok]) / (h * sig[ok])
        for lv in levels:
            out[(int(h), _lkey(lv))] = float(np.quantile(ratio, lv, method="higher"))
    return out


def ewma_log_bound(sigma2_bar: np.ndarray, horizon: int, multiplier: float) -> np.ndarray:
    """Unclipped ``log(H * sigma2_bar * q)``; NaN where ``sigma2_bar`` is NaN or non-positive."""
    sig = np.asarray(sigma2_bar, dtype=np.float64)
    good = np.isfinite(sig) & (sig > 0)
    out = np.full(sig.shape, np.nan)
    out[good] = math.log(horizon) + np.log(sig[good]) + math.log(multiplier)
    return out


# ----------------------------------------------------------------------------------------------
# quantile-HAR
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class QHARSpec:
    """Design of the QHAR regression, fixed from the train fit rows: columns kept, scaling, symbols."""

    symbols: tuple[str, ...]            # sorted; the first is the reference level of the symbol indicators
    columns: tuple[str, ...]            # design columns after dropping duplicates, in order (const first)
    dropped: dict[str, str]             # dropped column -> the earlier identical column it duplicates
    mean: dict[str, float]              # train-fit-row mean of each continuous column
    std: dict[str, float]               # ... and std (ddof 0; 1.0 if degenerate)
    log_eps: float


@dataclass(frozen=True)
class QHARFit:
    """One fitted quantile regression (a horizon and a level)."""

    horizon: int
    level: float
    params: np.ndarray                  # one coefficient per ``QHARSpec.columns`` (standardised scale)
    n_fit: int
    iterations: int
    hit_max_iter: bool
    fit_warnings: tuple[str, ...] = field(default=())


def _raw_design(table: pd.DataFrame, symbols: Sequence[str], log_eps: float) -> pd.DataFrame:
    """All candidate QHAR columns (before duplicate removal / scaling); rows with non-finite features are NaN."""
    cols: dict[str, np.ndarray] = {"const": np.ones(len(table))}
    for name in LOG_FEATURES:
        cols[f"log_{name}"] = safe_log(table[name], log_eps)
    for name in LEVEL_FEATURES:
        cols[name] = table[name].to_numpy(dtype=np.float64)
    hour = table["hour_of_day"].to_numpy()
    dow = table["day_of_week"].to_numpy()
    for h in range(1, HOURS_PER_DAY):
        cols[f"hour_{h}"] = (hour == h).astype(np.float64)
    for d in range(1, 7):
        cols[f"dow_{d}"] = (dow == d).astype(np.float64)
    sym = table["symbol"].to_numpy()
    unseen = set(pd.unique(sym)) - set(symbols)
    if unseen:
        raise ValueError(f"symbols {sorted(unseen)} were not in the train fit rows {list(symbols)}")
    for s in symbols[1:]:
        cols[f"sym_{s}"] = (sym == s).astype(np.float64)
    design = pd.DataFrame(cols, index=table.index)
    design.loc[~finite_feature_mask(table), :] = np.nan
    return design


def _continuous(columns: Sequence[str]) -> list[str]:
    return [c for c in columns if c.startswith("log_") or c in LEVEL_FEATURES]


def build_qhar_spec(train: pd.DataFrame, settings: BaseSettings | None = None,
                    fit_mask: np.ndarray | None = None) -> QHARSpec:
    """Fix the QHAR design from TRAIN rows with finite features (optionally restricted by ``fit_mask``)."""
    s = settings or BaseSettings()
    symbols = tuple(sorted(pd.unique(train["symbol"])))
    design = _raw_design(train, symbols, s.log_eps)
    rows = finite_feature_mask(train)
    if fit_mask is not None:
        rows &= np.asarray(fit_mask, dtype=bool)
    if rows.sum() < MIN_FIT_ROWS:
        raise ValueError(f"only {int(rows.sum())} train rows with finite features to build the QHAR design")
    values = design.to_numpy(dtype=np.float64)[rows]
    names = list(design.columns)
    kept: list[str] = []
    dropped: dict[str, str] = {}
    for j, name in enumerate(names):
        twin = next((names[i] for i in (names.index(k) for k in kept)
                     if np.allclose(values[:, j], values[:, i], rtol=0.0, atol=1e-12)), None)
        if twin is None and name != "const" and np.ptp(values[:, j]) == 0.0:
            twin = CONSTANT_TWIN          # constant on the fit rows (a dummy level absent from a small subset)
        if twin is None:
            kept.append(name)
        else:
            dropped[name] = twin
    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    for c in _continuous(kept):
        v = values[:, names.index(c)]
        sd = float(v.std())
        mean[c] = float(v.mean())
        std[c] = sd if math.isfinite(sd) and sd > 0 else 1.0
    return QHARSpec(symbols, tuple(kept), dropped, mean, std, s.log_eps)


def qhar_matrix(table: pd.DataFrame, spec: QHARSpec) -> np.ndarray:
    """Standardised design matrix (n x p) for ``table``; rows with non-finite features are all-NaN."""
    design = _raw_design(table, spec.symbols, spec.log_eps)[list(spec.columns)]
    for c in spec.mean:
        design[c] = (design[c] - spec.mean[c]) / spec.std[c]
    return design.to_numpy(dtype=np.float64)


def fit_qhar(train: pd.DataFrame, spec: QHARSpec, horizons: Sequence[int], levels: Sequence[float],
             settings: BaseSettings | None = None, fit_mask: np.ndarray | None = None
             ) -> dict[tuple[int, float], QHARFit]:
    """One ``statsmodels`` ``QuantReg`` per (horizon, level) on train rows with finite features and a
    non-void finite label (optionally restricted by ``fit_mask``). Convergence is recorded per fit."""
    from statsmodels.regression.quantile_regression import QuantReg

    s = settings or BaseSettings()
    x_all = qhar_matrix(train, spec)
    extra = np.ones(len(train), dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    fits: dict[tuple[int, float], QHARFit] = {}
    for h in horizons:
        ok = fit_row_mask(train, h) & extra
        if ok.sum() < max(MIN_FIT_ROWS, 2 * len(spec.columns)):
            raise ValueError(f"horizon {h}: only {int(ok.sum())} usable rows for {len(spec.columns)} QHAR columns")
        x = x_all[ok]
        y = train[f"log_y_{h}"].to_numpy(dtype=np.float64)[ok]
        if np.linalg.matrix_rank(x) < x.shape[1]:
            raise ValueError(f"horizon {h}: QHAR design is rank deficient ({np.linalg.matrix_rank(x)} < {x.shape[1]})")
        for lv in levels:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = QuantReg(y, x).fit(q=float(lv), vcov="iid", max_iter=s.qr_max_iter, p_tol=s.qr_p_tol)
            fits[(int(h), _lkey(lv))] = QHARFit(
                horizon=int(h), level=_lkey(lv), params=np.asarray(res.params, dtype=np.float64),
                n_fit=int(ok.sum()), iterations=int(res.iterations),
                hit_max_iter=bool(int(res.iterations) >= s.qr_max_iter),
                fit_warnings=tuple(sorted({f"{w.category.__name__}: {w.message}" for w in caught})))
    return fits


def qhar_log_bound(x: np.ndarray, fit: QHARFit) -> np.ndarray:
    """Unclipped linear prediction ``x @ params`` (NaN rows stay NaN)."""
    if x.shape[1] != fit.params.shape[0]:
        raise ValueError(f"design has {x.shape[1]} columns, fit has {fit.params.shape[0]} coefficients")
    return x @ fit.params


# ----------------------------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------------------------
def raw_exceedance(b: np.ndarray, log_y: np.ndarray, void: np.ndarray) -> float:
    """Fraction of ``log_y > b`` over non-void rows with finite ``b`` and ``log_y`` (NaN if none)."""
    b = np.asarray(b, dtype=np.float64)
    y = np.asarray(log_y, dtype=np.float64)
    ok = ~np.asarray(void, dtype=bool) & np.isfinite(b) & np.isfinite(y)
    return float(np.mean(y[ok] > b[ok])) if ok.any() else float("nan")


def b_hat(b: np.ndarray, log_y: np.ndarray, void: np.ndarray) -> float:
    """``B_hat = max |log_y - b|`` over non-void rows with finite ``b`` and ``log_y`` (ADR-001); NaN if none."""
    b = np.asarray(b, dtype=np.float64)
    y = np.asarray(log_y, dtype=np.float64)
    ok = ~np.asarray(void, dtype=bool) & np.isfinite(b) & np.isfinite(y)
    return float(np.max(np.abs(y[ok] - b[ok]))) if ok.any() else float("nan")


def base_summary_row(b: np.ndarray, log_y: np.ndarray, void: np.ndarray, level: float,
                     n_clip_lo: int = 0, n_clip_hi: int = 0) -> dict[str, Any]:
    """Counts, raw exceedance, B_hat and mean log-scale pinball loss (protocol metric 2) of one base column."""
    b = np.asarray(b, dtype=np.float64)
    y = np.asarray(log_y, dtype=np.float64)
    ok = ~np.asarray(void, dtype=bool) & np.isfinite(b) & np.isfinite(y)
    if ok.any():
        miss = (y[ok] > b[ok]).astype(np.float64)
        # S(u, y) = (1{y <= u} - L) * (log u - log y), the GPL-consistent score of the protocol.
        pinball = float(np.mean(((1.0 - miss) - level) * (b[ok] - y[ok])))
    else:
        pinball = float("nan")
    return {
        "n_rows": int(b.shape[0]), "n_finite_b": int(np.isfinite(b).sum()), "n_eval": int(ok.sum()),
        "exceedance": raw_exceedance(b, y, void), "b_hat": b_hat(b, y, void),
        "n_clip_lo": int(n_clip_lo), "n_clip_hi": int(n_clip_hi), "mean_pinball": pinball,
    }


def validate_contract(preds: pd.DataFrame) -> None:
    """Assert the base-prediction contract: columns, dtypes, level/model/split values, unique keys."""
    if tuple(preds.columns) != CONTRACT_COLUMNS:
        raise ValueError(f"columns {tuple(preds.columns)} != contract {CONTRACT_COLUMNS}")
    kinds = {"bar_id": "i", "horizon": "i", "seed": "i", "level": "f", "b": "f"}
    for col, kind in kinds.items():
        if preds[col].dtype.kind != kind:
            raise TypeError(f"column {col!r} has dtype {preds[col].dtype}, expected kind {kind!r}")
    for col in ("symbol", "model", "split"):
        if not pd.api.types.is_string_dtype(preds[col]):
            raise TypeError(f"column {col!r} must be a string column, got {preds[col].dtype}")
    if not pd.api.types.is_datetime64_any_dtype(preds["close_time"]):
        raise TypeError("close_time must be datetime64")
    if not set(preds["split"].unique()) <= {"train", "val"}:
        raise ValueError(f"split values {sorted(preds['split'].unique())} not in train/val")
    if not set(preds["model"].unique()) <= set(MODELS) | {"tcn"}:
        raise ValueError(f"unknown model names {sorted(preds['model'].unique())}")
    if preds.duplicated(["model", "seed", "symbol", "bar_id", "horizon", "level"]).any():
        raise ValueError("duplicate (model, seed, symbol, bar_id, horizon, level) keys")


# ----------------------------------------------------------------------------------------------
# end-to-end builder
# ----------------------------------------------------------------------------------------------
@dataclass
class BaseResult:
    """Output of :func:`build_base_predictions`: the contract table, per-column summary, fitted parameters."""

    preds: pd.DataFrame
    summary: pd.DataFrame
    info: dict[str, Any]


def build_base_predictions(train: pd.DataFrame, val: pd.DataFrame, models: Sequence[str],
                           horizons: Sequence[int], levels: Sequence[float],
                           settings: BaseSettings | None = None,
                           fit_mask: np.ndarray | None = None) -> BaseResult:
    """Fit the requested bases on ``train`` only and predict every origin of ``train`` and ``val``.

    ``fit_mask`` (bool over the rows of ``train``) restricts the rows the PARAMETERS are fitted on (the
    EWMA multipliers, the QHAR design scaling and coefficients); ``--quick`` uses it. The clip range always
    uses all usable train labels. Predictions for a val row use only that row's features, the train-fitted
    parameters and (EWMA) the hourly RV history up to the row.
    """
    s = settings or BaseSettings()
    s.validate()
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise ValueError(f"unknown models {unknown}; known: {list(MODELS)}")
    horizons = [int(h) for h in horizons]
    levels = [_lkey(lv) for lv in levels]
    validate_table(train, horizons, "train")
    validate_table(val, horizons, "val")
    if not (train["split"] == "train").all() or not (val["split"] == "val").all():
        raise ValueError("train/val tables must carry split == 'train' / 'val'")
    if fit_mask is not None and np.asarray(fit_mask).shape != (len(train),):
        raise ValueError("fit_mask must have one entry per train row")

    keep = list(TABLE_COLUMNS) + [c for h in horizons for c in (f"void_{h}", f"log_y_{h}")]
    both = pd.concat([train[keep], val[keep]], ignore_index=True)
    n_train = len(train)
    is_train = np.arange(len(both)) < n_train
    ok_feat = finite_feature_mask(both)
    bounds = clip_bounds(train, horizons, s)

    raw: dict[tuple[str, int, float], np.ndarray] = {}
    info: dict[str, Any] = {
        "settings": asdict(s), "horizons": horizons, "levels": levels,
        "clip": {str(h): {"lo": lo, "hi": hi, "quantile": s.clip_quantile, "margin": s.clip_margin}
                 for h, (lo, hi) in bounds.items()},
        "fit_rows_restricted": fit_mask is not None,
    }
    if "ewma" in models:
        lam_1h = ewma_lambda(s.lambda_daily, HOURS_PER_DAY)
        sigma2 = ewma_sigma2_table(both, s)
        mult = fit_ewma_multipliers(train, sigma2[:n_train], horizons, levels, fit_mask)
        info["ewma"] = {
            "lambda_daily": s.lambda_daily, "lambda_1h": lam_1h, "lambda_5m": ewma_lambda(s.lambda_daily, BARS_PER_DAY),
            "burn_in_hours": math.log(1.0 - s.min_weight_frac) / math.log(lam_1h),
            "n_sigma2_finite": int(np.isfinite(sigma2).sum()),
            "multipliers": {f"{h}_{lv}": q for (h, lv), q in mult.items()},
        }
        for h in horizons:
            for lv in levels:
                raw[("ewma", h, lv)] = ewma_log_bound(sigma2, h, mult[(h, lv)])
    if "qhar" in models:
        spec = build_qhar_spec(train, s, fit_mask)
        fits = fit_qhar(train, spec, horizons, levels, s, fit_mask)
        x_all = qhar_matrix(both, spec)
        info["qhar"] = {
            "symbols": list(spec.symbols), "columns": list(spec.columns), "dropped_duplicates": dict(spec.dropped),
            "standardisation": {"mean": spec.mean, "std": spec.std},
            "fits": {f"{h}_{lv}": {"n_fit": f.n_fit, "iterations": f.iterations, "hit_max_iter": f.hit_max_iter,
                                   "warnings": list(f.fit_warnings),
                                   "coefficients": dict(zip(spec.columns, map(float, f.params)))}
                     for (h, lv), f in fits.items()},
        }
        for (h, lv), f in fits.items():
            raw[("qhar", h, lv)] = qhar_log_bound(x_all, f)

    frames: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    clipped_b: dict[tuple[str, int, float], np.ndarray] = {}
    for model in models:
        for h in horizons:
            lo, hi = bounds[h]
            log_y = both[f"log_y_{h}"].to_numpy(dtype=np.float64)
            void = both[f"void_{h}"].to_numpy(dtype=bool)
            for lv in levels:
                b_raw = np.where(ok_feat, raw[(model, h, lv)], np.nan)
                b, _, _ = apply_clip(b_raw, lo, hi)
                clipped_b[(model, h, lv)] = b
                frames.append(pd.DataFrame({
                    "symbol": both["symbol"].array, "bar_id": both["bar_id"].to_numpy(dtype=np.int64),
                    "close_time": both["close_time"].array, "horizon": np.int64(h), "level": float(lv),
                    "model": model, "seed": np.int64(DETERMINISTIC_SEED), "b": b,
                    "split": both["split"].array}))
                for split, sel in (("train", is_train), ("val", ~is_train)):
                    _, n_lo, n_hi = apply_clip(b_raw[sel], lo, hi)
                    row = base_summary_row(b[sel], log_y[sel], void[sel], lv, n_lo, n_hi)
                    sym = both["symbol"].to_numpy()[sel]
                    row["exceedance_by_symbol"] = {
                        str(sy): raw_exceedance(b[sel][sym == sy], log_y[sel][sym == sy], void[sel][sym == sy])
                        for sy in pd.unique(sym)}
                    summaries.append({"model": model, "horizon": h, "level": lv, "split": split, **row})
    preds = pd.concat(frames, ignore_index=True)
    validate_contract(preds)

    info["crossing"] = _crossing_diagnostics(clipped_b, both, models, horizons, levels, is_train)
    return BaseResult(preds=preds, summary=pd.DataFrame(summaries), info=info)


def _crossing_diagnostics(clipped_b: Mapping[tuple[str, int, float], np.ndarray], both: pd.DataFrame,
                          models: Sequence[str], horizons: Sequence[int], levels: Sequence[float],
                          is_train: np.ndarray) -> dict[str, dict[str, float]]:
    """Fraction of rows where the higher level's bound is below the lower level's (quantile crossing)."""
    out: dict[str, dict[str, float]] = {}
    lv_sorted = sorted(levels)
    for model in models:
        for h in horizons:
            for lo_lv, hi_lv in itertools.pairwise(lv_sorted):
                b_lo, b_hi = clipped_b[(model, h, lo_lv)], clipped_b[(model, h, hi_lv)]
                fin = np.isfinite(b_lo) & np.isfinite(b_hi)
                for split, sel in (("train", is_train), ("val", ~is_train)):
                    m = fin & sel
                    out.setdefault(f"{model}_{h}_{hi_lv}_vs_{lo_lv}", {})[split] = (
                        float(np.mean(b_hi[m] < b_lo[m])) if m.any() else float("nan"))
    return out
