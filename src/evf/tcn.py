"""Pooled dilated causal TCN base forecaster for upper quantiles of log cumulative variance (Phase 3, task 3.2).

Target. For an hourly origin k and horizon H (bars) the label is ``log_y_H = log sum_{j=1..H} x_{k+j}``
(``evf.labels``). One pooled model (both symbols) outputs, for every configured horizon H and level
tau in ``quantiles``, a predicted log upper bound ``b`` of ``log_y_H``. The calibrators consume ``b`` as
``base_log_upper`` (docs/decisions/ADR-001-score-space.md), after the clip to a sane range
(:func:`clip_bounds`, :func:`apply_clip`).

Inputs (gate decision Q10: hourly-aggregated inputs, base model fixed after 2022).
* A sequence of the last ``L = lookback_bars // step_stride_bars`` (= 168) hourly steps of the per-origin
  features ``step_features`` (log_rv_1h, ret_1h, absret_1h, logvol_1h), taken from the SAME symbol's origin
  rows at bar_id - 12 j, j = 0..L-1 (j = 0 is the origin itself). Step features are standardised with the
  train-only statistics of ``scaler.json`` and clipped at +-``input_clip``. A sequence with ANY step that is
  absent from the processed files (purged boundary, halt, history shorter than L) or non-finite is dropped
  (:func:`sequence_status` gives the cause; the origin gets ``b = NaN``).
* Static features of the origin row: log of rv_6h, rv_24h, rv_7d, har_d, har_w, har_m (standardised with
  train-only statistics of the log values, fitted here because ``scaler.json`` holds raw-scale moments),
  sin/cos of hour_of_day and day_of_week, one-hot symbol.

No look-ahead, by construction. :func:`build_hourly_grid` places each origin row on a dense per-symbol hourly
grid; the sequence of origin g reads grid cells g-L+1..g only (:func:`gather_sequences`), and the static
vector reads the origin's own row only. ``tests/test_tcn.py`` perturbs rows strictly after an origin and
asserts that nothing the model sees at that origin changes. Train rows are never trained on a label of the
validation period, the scalers and the clip range come from train rows only, and validation rows are used
for early stopping (the one validation use the brief allows). The sealed test set is never opened:
:func:`load_inputs` runs ``evf.sealed.assert_not_sealed`` on every path and refuses frames whose
``close_time`` reaches the sealed cutoff.

Model. :class:`QuantileTCN`: dilated causal residual TCN (``channels``, ``kernel_size``, ``dilations``,
two convolutions per block, ReLU, dropout) over the sequence; the encoder output at the last (= origin) step is
concatenated with the static vector, passed through one hidden layer (``head_hidden``) and mapped to
``n_horizons x n_levels`` values. Monotone quantiles: the lowest level is predicted directly and every higher
level adds ``softplus(gap)`` to the level below, so q95 >= q90 always (strict in exact arithmetic; in float32
a gap below ~1e-7 x |q90| rounds to equality, never to a reversal). The trunk is shared across horizons
(Q10: one shared trunk, one linear read-out per horizon and level).

Loss. Sum over (horizon, level) of the mean pinball loss on ``log_y_H`` over rows whose label is non-void and
finite (rows with a void or non-finite label for one horizon still train the other horizons).

Reproducibility. Weight init and the shuffle/dropout streams use explicit generators only (``torch.Generator``
for init and dropout masks, ``numpy.random.Generator`` for the data order); no global RNG state is read.
On CPU a forward pass is bit-reproducible per seed; MPS/CUDA kernels are not guaranteed bit-exact.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from evf.sealed import SealedDataError, assert_not_sealed, sealed_cutoff

__all__ = [
    "DEFAULT_STATIC_LOG_FEATURES",
    "DEFAULT_STEP_FEATURES",
    "MODEL_NAME",
    "SEQ_ABSENT",
    "SEQ_BEFORE_START",
    "SEQ_NAN_STEP",
    "SEQ_OK",
    "CausalConv1d",
    "DeviceRows",
    "EarlyStopper",
    "FitResult",
    "GenDropout",
    "HourlyGrid",
    "QuantileTCN",
    "RowSet",
    "TCNConfig",
    "TCNData",
    "TemporalBlock",
    "apply_clip",
    "attach_dropout_generator",
    "build_hourly_grid",
    "build_tcn_data",
    "clip_bounds",
    "data_report",
    "fit_tcn",
    "gather_sequences",
    "init_output_bias",
    "init_weights",
    "labels_outside_clip",
    "load_checkpoint",
    "load_inputs",
    "make_batch",
    "pick_device",
    "pinball_objective",
    "pinball_sums",
    "predict_log_bounds",
    "predictions_table",
    "receptive_field",
    "save_checkpoint",
    "sequence_status",
    "subsample_rows",
    "summarize_base",
    "with_overrides",
]

MODEL_NAME = "tcn"
DEFAULT_STEP_FEATURES: tuple[str, ...] = ("log_rv_1h", "ret_1h", "absret_1h", "logvol_1h")
DEFAULT_STATIC_LOG_FEATURES: tuple[str, ...] = ("rv_6h", "rv_24h", "rv_7d", "har_d", "har_w", "har_m")

SEQ_OK, SEQ_BEFORE_START, SEQ_ABSENT, SEQ_NAN_STEP = 0, 1, 2, 3
SEQ_REASONS = {SEQ_OK: "ok", SEQ_BEFORE_START: "history_before_first_row", SEQ_ABSENT: "absent_row_in_history",
               SEQ_NAN_STEP: "nonfinite_step_in_history"}
DROPOUT_SEED_OFFSET = 1_000_003      # keeps the dropout stream distinct from the init stream for one seed


# ----------------------------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TCNConfig:
    """Everything the model and the training loop read; built from configs/model_tcn.yaml + base.yaml."""

    horizons: tuple[int, ...] = (12, 72, 288)
    levels: tuple[float, ...] = (0.90, 0.95)
    lookback_bars: int = 2016
    step_stride_bars: int = 12
    step_features: tuple[str, ...] = DEFAULT_STEP_FEATURES
    static_log_features: tuple[str, ...] = DEFAULT_STATIC_LOG_FEATURES
    channels: tuple[int, ...] = (32, 32, 32, 32)
    kernel_size: int = 3
    dilations: tuple[int, ...] = (1, 3, 9, 27)
    dropout: float = 0.1
    head_hidden: int = 64
    input_clip: float | None = 10.0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    eval_batch_size: int = 1024
    max_epochs: int = 50
    patience: int = 5
    min_delta: float = 0.0
    clip_lo_quantile: float = 1e-4
    clip_hi_quantile: float = 1.0 - 1e-4
    clip_margin: float = 1.0

    def __post_init__(self) -> None:
        if not self.horizons or any(int(h) <= 0 for h in self.horizons) or len(set(self.horizons)) != len(self.horizons):
            raise ValueError(f"horizons must be distinct positive ints, got {self.horizons}")
        lv = list(self.levels)
        if not lv or any(not 0.0 < q < 1.0 for q in lv) or any(b <= a for a, b in itertools.pairwise(lv)):
            raise ValueError(f"levels must be strictly increasing in (0, 1), got {self.levels}")
        if self.lookback_bars % self.step_stride_bars != 0 or self.lookback_bars < self.step_stride_bars:
            raise ValueError("lookback_bars must be a positive multiple of step_stride_bars")
        if len(self.channels) < 1 or len(self.dilations) != len(self.channels):
            raise ValueError("dilations must have one entry per channel block "
                             f"(channels={self.channels}, dilations={self.dilations})")
        if self.kernel_size < 1 or any(d < 1 for d in self.dilations):
            raise ValueError("kernel_size and dilations must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.input_clip is not None and self.input_clip <= 0:
            raise ValueError("input_clip must be positive or None")

    @property
    def seq_len(self) -> int:
        """Number of hourly steps in an input sequence (168 for 2016 bars at stride 12)."""
        return self.lookback_bars // self.step_stride_bars

    @property
    def n_horizons(self) -> int:
        return len(self.horizons)

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    @staticmethod
    def from_mappings(model_cfg: Mapping[str, Any], base_cfg: Mapping[str, Any] | None = None) -> TCNConfig:
        """Build from the parsed YAML mappings (``configs/model_tcn.yaml``, ``configs/base.yaml``).

        Keeps the original keys of model_tcn.yaml (lookback_bars, channels, kernel_size, dropout, target, loss,
        quantiles, monotone_quantiles, optimizer, batch_size, max_epochs, early_stopping, seeds) and reads the
        horizons from ``base_cfg['horizons_bars']``. Unsupported settings raise instead of being ignored.
        """
        m = dict(model_cfg)
        if m.get("target", "log_cumulative_variance") != "log_cumulative_variance":
            raise ValueError(f"unsupported target {m.get('target')!r}")
        if m.get("loss", "pinball") != "pinball":
            raise ValueError(f"unsupported loss {m.get('loss')!r}")
        if not m.get("monotone_quantiles", True):
            raise ValueError("monotone_quantiles must be true (the heads are monotone by construction)")
        opt = dict(m.get("optimizer", {}))
        if str(opt.get("name", "adamw")).lower() != "adamw":
            raise ValueError(f"unsupported optimizer {opt.get('name')!r}")
        es = dict(m.get("early_stopping", {}))
        if es.get("metric", "val_pinball") != "val_pinball":
            raise ValueError(f"unsupported early-stopping metric {es.get('metric')!r}")
        clip = dict(m.get("b_clip", {}))
        horizons = m.get("horizons") or (base_cfg or {}).get("horizons_bars") or TCNConfig.horizons
        channels = tuple(int(c) for c in m.get("channels", TCNConfig.channels))
        dil = m.get("dilations")
        dilations = tuple(int(d) for d in dil) if dil else tuple(2 ** i for i in range(len(channels)))
        ic = m.get("input_clip", TCNConfig.input_clip)
        return TCNConfig(
            horizons=tuple(int(h) for h in horizons),
            levels=tuple(float(q) for q in m.get("quantiles", TCNConfig.levels)),
            lookback_bars=int(m.get("lookback_bars", TCNConfig.lookback_bars)),
            step_stride_bars=int(m.get("step_stride_bars", TCNConfig.step_stride_bars)),
            step_features=tuple(m.get("step_features", DEFAULT_STEP_FEATURES)),
            static_log_features=tuple(m.get("static_log_features", DEFAULT_STATIC_LOG_FEATURES)),
            channels=channels,
            kernel_size=int(m.get("kernel_size", TCNConfig.kernel_size)),
            dilations=dilations,
            dropout=float(m.get("dropout", TCNConfig.dropout)),
            head_hidden=int(m.get("head_hidden", TCNConfig.head_hidden)),
            input_clip=None if ic is None else float(ic),
            lr=float(opt.get("lr", TCNConfig.lr)),
            weight_decay=float(opt.get("weight_decay", TCNConfig.weight_decay)),
            batch_size=int(m.get("batch_size", TCNConfig.batch_size)),
            eval_batch_size=int(m.get("eval_batch_size", TCNConfig.eval_batch_size)),
            max_epochs=int(m.get("max_epochs", TCNConfig.max_epochs)),
            patience=int(es.get("patience", TCNConfig.patience)),
            min_delta=float(es.get("min_delta", TCNConfig.min_delta)),
            clip_lo_quantile=float(clip.get("lo_quantile", TCNConfig.clip_lo_quantile)),
            clip_hi_quantile=float(clip.get("hi_quantile", TCNConfig.clip_hi_quantile)),
            clip_margin=float(clip.get("margin", TCNConfig.clip_margin)),
        )


def receptive_field(kernel_size: int, dilations: Sequence[int], convs_per_block: int = 2) -> int:
    """Receptive field (in steps) of the last output of a stack of causal dilated residual blocks."""
    return 1 + convs_per_block * (kernel_size - 1) * int(sum(dilations))


# ----------------------------------------------------------------------------------------------
# inputs: loading (sealed-guarded), hourly grid, sequences
# ----------------------------------------------------------------------------------------------
def load_inputs(data_dir: str | Path, base_cfg: Mapping[str, Any] | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read ``train.parquet``, ``val.parquet`` and ``scaler.json`` from ``data_dir`` (never the sealed test set).

    ``assert_not_sealed`` runs on every path before it is opened. The frames must be single-split files, and
    when ``base_cfg`` carries ``splits.test`` no ``close_time`` may reach the sealed cutoff (a violation is a
    build bug and raises :class:`SealedDataError`). The scaler must have been fitted on train rows.
    """
    d = Path(data_dir)
    paths = {"train": d / "train.parquet", "val": d / "val.parquet", "scaler": d / "scaler.json"}
    for p in paths.values():
        assert_not_sealed(p)
    train = pd.read_parquet(paths["train"])
    val = pd.read_parquet(paths["val"])
    scaler = json.loads(paths["scaler"].read_text())
    for name, frame in (("train", train), ("val", val)):
        if "split" in frame.columns and not (frame["split"].astype(str) == name).all():
            raise ValueError(f"{paths[name]} must contain only split == {name!r} rows")
        if base_cfg is not None and "splits" in base_cfg and "test" in base_cfg["splits"]:
            cutoff = sealed_cutoff(base_cfg)
            close = pd.to_datetime(frame["close_time"], utc=True)
            if bool((close >= cutoff).any()):
                raise SealedDataError(f"{paths[name]} has rows at or after the sealed cutoff {cutoff.isoformat()}")
    if scaler.get("fitted_on", "train") != "train":
        raise ValueError(f"scaler.json must be fitted on train rows, got fitted_on={scaler.get('fitted_on')!r}")
    return train, val, scaler


@dataclass
class HourlyGrid:
    """Dense per-symbol hourly grid of step features.

    ``values[s, t, f]`` is the feature of the origin row of symbol ``s`` at grid slot ``g0 + t`` (slot =
    ``(bar_id + 1) // stride``); NaN where the row is absent or the feature is non-finite; ``present[s, t]``
    is True iff the processed files hold a row for that slot.
    """

    symbols: tuple[str, ...]
    g0: int
    stride_bars: int
    values: np.ndarray            # [S, T, F]
    present: np.ndarray           # [S, T] bool

    @property
    def n_slots(self) -> int:
        return int(self.values.shape[1])


def _slot(bar_id: np.ndarray, stride_bars: int) -> np.ndarray:
    b = np.asarray(bar_id, dtype=np.int64)
    if np.any((b + 1) % stride_bars != 0):
        raise ValueError(f"every row must be an origin: (bar_id + 1) % {stride_bars} == 0")
    return (b + 1) // stride_bars


def build_hourly_grid(frame: pd.DataFrame, columns: Sequence[str], symbols: Sequence[str],
                      stride_bars: int = 12) -> HourlyGrid:
    """Place the ``columns`` of every origin row of ``frame`` on the dense (symbol, hour) grid.

    The grid spans the first to the last slot of the frame, so rows missing from the frame become absent
    cells (never interpolated or forward-filled). Duplicate (symbol, bar_id) rows raise.
    """
    cols = list(columns)
    sym = pd.Categorical(frame["symbol"], categories=list(symbols)).codes.astype(np.int64)
    if np.any(sym < 0):
        raise ValueError("frame holds a symbol outside `symbols`")
    slot = _slot(frame["bar_id"].to_numpy(), stride_bars)
    g0, g1 = int(slot.min()), int(slot.max())
    n_slots = g1 - g0 + 1
    t = slot - g0
    values = np.full((len(symbols), n_slots, len(cols)), np.nan, dtype=np.float64)
    present = np.zeros((len(symbols), n_slots), dtype=bool)
    present[sym, t] = True
    if int(present.sum()) != len(frame):
        raise ValueError("duplicate (symbol, bar_id) rows")
    values[sym, t, :] = frame[cols].to_numpy(dtype=np.float64)
    return HourlyGrid(tuple(symbols), g0, int(stride_bars), values, present)


def sequence_status(grid: HourlyGrid, sym_idx: np.ndarray, g_idx: np.ndarray, length: int) -> np.ndarray:
    """Per origin ``(sym_idx, g_idx)``: ``SEQ_OK`` or the first cause (in this priority) that kills its window.

    The window is grid cells ``g-length+1 .. g`` of the origin's symbol. Causes: ``SEQ_BEFORE_START`` (the
    window starts before the first slot of the grid), ``SEQ_ABSENT`` (a cell has no row in the processed
    files: purged boundary origin, halt), ``SEQ_NAN_STEP`` (a row is present but a step feature is
    non-finite). Reads only cells at or before ``g``.
    """
    s = np.asarray(sym_idx, dtype=np.int64)
    g = np.asarray(g_idx, dtype=np.int64)
    n_sym = grid.present.shape[0]
    finite = np.isfinite(grid.values).all(axis=-1)
    absent = ~grid.present
    nanstep = grid.present & ~finite

    def cum(a: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros((n_sym, 1), dtype=np.int64), np.cumsum(a, axis=1, dtype=np.int64)], axis=1)

    ca, cn = cum(absent), cum(nanstep)
    start = g - int(length) + 1
    s0 = np.maximum(start, 0)
    n_abs = ca[s, g + 1] - ca[s, s0]
    n_nan = cn[s, g + 1] - cn[s, s0]
    status = np.full(len(g), SEQ_OK, dtype=np.int8)
    status[n_nan > 0] = SEQ_NAN_STEP
    status[n_abs > 0] = SEQ_ABSENT
    status[start < 0] = SEQ_BEFORE_START
    return status


def gather_sequences(values: np.ndarray, sym_idx: np.ndarray, g_idx: np.ndarray, length: int) -> np.ndarray:
    """Windows ``values[s, g-length+1 .. g, :]`` -> array ``[N, length, F]`` (oldest step first, origin last).

    Reference (numpy) implementation of the gather the training loop does on the device; only cells at or
    before ``g`` are read. The caller must have checked :func:`sequence_status` (cells before the grid start
    wrap around otherwise).
    """
    offs = np.arange(-length + 1, 1, dtype=np.int64)
    pos = np.asarray(g_idx, dtype=np.int64)[:, None] + offs[None, :]
    return values[np.asarray(sym_idx, dtype=np.int64)[:, None], pos, :]


# ----------------------------------------------------------------------------------------------
# row sets and data assembly
# ----------------------------------------------------------------------------------------------
@dataclass
class RowSet:
    """Origin rows of one split: identifiers, positions on the grid, static features and labels."""

    meta: pd.DataFrame            # symbol, bar_id, close_time, split (RangeIndex)
    sym: np.ndarray               # int64 [N] symbol code
    g: np.ndarray                 # int64 [N] grid slot index (position in the grid, 0-based)
    static: np.ndarray            # float32 [N, D]; NaN where static_ok is False
    static_ok: np.ndarray         # bool [N]
    seq_status: np.ndarray        # int8 [N]  (SEQ_* codes)
    y: np.ndarray                 # float64 [N, nH] log_y_H, NaN where not label_ok
    label_ok: np.ndarray          # bool [N, nH]: non-void and finite
    n_clipped_inputs: int = 0     # standardised step entries clipped at +-input_clip in this split's rows

    def __len__(self) -> int:
        return len(self.sym)

    @property
    def ok(self) -> np.ndarray:
        """Rows the model can score: complete finite sequence AND finite static vector."""
        return (self.seq_status == SEQ_OK) & self.static_ok

    @property
    def trainable(self) -> np.ndarray:
        """Scorable rows with at least one usable label."""
        return self.ok & self.label_ok.any(axis=1)

    def take(self, idx: np.ndarray) -> RowSet:
        idx = np.asarray(idx, dtype=np.int64)
        return RowSet(self.meta.iloc[idx].reset_index(drop=True), self.sym[idx], self.g[idx], self.static[idx],
                      self.static_ok[idx], self.seq_status[idx], self.y[idx], self.label_ok[idx],
                      self.n_clipped_inputs)


@dataclass
class TCNData:
    """Everything the model needs, built from the train and validation frames (no sealed data)."""

    cfg: TCNConfig
    symbols: tuple[str, ...]
    grid: HourlyGrid                         # standardised (and clipped) step features, float64
    step_mean: np.ndarray
    step_std: np.ndarray
    static_names: list[str]
    static_mean: np.ndarray                  # statistics of the log static features (train rows only)
    static_std: np.ndarray
    train: RowSet
    val: RowSet
    clip_bounds: dict[int, tuple[float, float]] = field(default_factory=dict)


def _cyclical(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    ang = 2.0 * np.pi * np.asarray(values, dtype=np.float64) / period
    return np.sin(ang), np.cos(ang)


def _log_static(frame: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    """log of the positive-valued static columns; non-positive or non-finite entries become NaN."""
    v = frame[list(names)].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(v > 0, np.log(np.where(v > 0, v, 1.0)), np.nan)
    return np.where(np.isfinite(out), out, np.nan)


def _static_matrix(frame: pd.DataFrame, cfg: TCNConfig, symbols: Sequence[str], mean: np.ndarray,
                   std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(static [N, D] float32, finite [N]) for the rows of ``frame``; uses the row's own columns only."""
    logs = (_log_static(frame, cfg.static_log_features) - mean) / std
    sh, ch = _cyclical(frame["hour_of_day"].to_numpy(), 24.0)
    sd, cd = _cyclical(frame["day_of_week"].to_numpy(), 7.0)
    sym = pd.Categorical(frame["symbol"], categories=list(symbols)).codes
    onehot = (sym[:, None] == np.arange(len(symbols))[None, :]).astype(np.float64)
    mat = np.concatenate([logs, sh[:, None], ch[:, None], sd[:, None], cd[:, None], onehot], axis=1)
    finite = np.isfinite(mat).all(axis=1)
    return np.where(finite[:, None], mat, np.nan).astype(np.float32), finite


def _step_scaler(scaler: Mapping[str, Any], cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    miss = [c for c in cols if c not in scaler["mean"] or c not in scaler["std"]]
    if miss:
        raise ValueError(f"scaler.json has no statistics for {miss}")
    mean = np.array([float(scaler["mean"][c]) for c in cols])
    std = np.array([float(scaler["std"][c]) for c in cols])
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    return mean, std


def _label_arrays(frame: pd.DataFrame, horizons: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """(y [N, nH], ok [N, nH]) = log_y_H and (non-void and finite)."""
    ys, oks = [], []
    for h in horizons:
        ly, vd = f"log_y_{h}", f"void_{h}"
        if ly not in frame.columns or vd not in frame.columns:
            raise KeyError(f"frame lacks {ly}/{vd}; horizons in the config must exist in the processed files")
        y = frame[ly].to_numpy(dtype=np.float64)
        ok = (~frame[vd].to_numpy(dtype=bool)) & np.isfinite(y)
        ys.append(np.where(ok, y, np.nan))
        oks.append(ok)
    return np.stack(ys, axis=1), np.stack(oks, axis=1)


def clip_bounds(train: pd.DataFrame, horizons: Sequence[int], lo_quantile: float = 1e-4,
                hi_quantile: float = 1.0 - 1e-4, margin: float = 1.0) -> dict[int, tuple[float, float]]:
    """Per-horizon clip range for ``b``: [q_lo - margin, q_hi + margin] of train ``log_y_H`` (non-void, finite).

    ADR-001: ``b`` is clipped to a fixed range fixed on training data so that the score bound ``B`` of the
    calibrator's long-run guarantee is finite; the range is recorded in meta.json with the number of rows
    where the clip was active.
    """
    out: dict[int, tuple[float, float]] = {}
    for h in horizons:
        y, ok = _label_arrays(train, [h])
        v = y[ok[:, 0], 0]
        if len(v) == 0:
            raise ValueError(f"no usable train labels for horizon {h}")
        lo, hi = np.quantile(v, [lo_quantile, hi_quantile])
        out[int(h)] = (float(lo - margin), float(hi + margin))
    return out


def apply_clip(b: np.ndarray, bounds: Mapping[int, tuple[float, float]], horizons: Sequence[int]
               ) -> tuple[np.ndarray, np.ndarray]:
    """Clip ``b[:, h, :]`` to ``bounds[horizons[h]]``; NaN stays NaN. Returns (clipped, active)."""
    out = np.array(b, dtype=np.float64, copy=True)
    active = np.zeros(out.shape, dtype=bool)
    for i, h in enumerate(horizons):
        lo, hi = bounds[int(h)]
        col = out[:, i, :]
        finite = np.isfinite(col)
        with np.errstate(invalid="ignore"):
            active[:, i, :] = finite & ((col < lo) | (col > hi))
        out[:, i, :] = np.where(finite, np.clip(col, lo, hi), np.nan)
    return out, active


def labels_outside_clip(rows: RowSet, bounds: Mapping[int, tuple[float, float]], horizons: Sequence[int]) -> dict:
    """Per horizon: how many usable ``log_y_H`` of ``rows`` lie below / above the clip range of ``b``.

    A diagnostic for ADR-001 (the clip bounds the *bound* b, not the labels): a validation year calmer or wilder
    than the train range shows up here even when no emitted b is clipped.
    """
    out: dict[str, dict] = {}
    for i, h in enumerate(horizons):
        lo, hi = bounds[int(h)]
        v = rows.y[rows.label_ok[:, i], i]
        out[str(int(h))] = {"n_labels": len(v), "n_below_lo": int((v < lo).sum()),
                            "n_above_hi": int((v > hi).sum()), "min": float(v.min()) if len(v) else None,
                            "max": float(v.max()) if len(v) else None}
    return out


def build_tcn_data(train: pd.DataFrame, val: pd.DataFrame, scaler: Mapping[str, Any], cfg: TCNConfig
                   ) -> TCNData:
    """Assemble grid, scalers and row sets from the processed train and validation frames.

    Both frames feed ONE per-symbol hourly grid so that the first validation origins can read their history
    from the train rows (inputs only: no label and no future row of an origin is ever read). The grid holds
    standardised step features: ``(v - mean) / std`` with the train-only moments of ``scaler.json``, clipped
    at +-``cfg.input_clip``. Static log-feature moments are fitted on train rows here. The clip range of
    ``b`` comes from the train labels (:func:`clip_bounds`).
    """
    symbols = tuple(sorted(set(train["symbol"].astype(str)) | set(val["symbol"].astype(str))))
    step_mean, step_std = _step_scaler(scaler, cfg.step_features)

    def standardise(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        z = (frame[list(cfg.step_features)].to_numpy(dtype=np.float64) - step_mean) / step_std
        n_clip = 0
        if cfg.input_clip is not None:
            with np.errstate(invalid="ignore"):
                n_clip = int((np.abs(z) > cfg.input_clip).sum())
            z = np.clip(z, -cfg.input_clip, cfg.input_clip)
        out = frame[["symbol", "bar_id"]].copy()
        for j, c in enumerate(cfg.step_features):
            out[c] = z[:, j]
        return out, n_clip

    ztrain, nc_train = standardise(train)
    zval, nc_val = standardise(val)
    grid = build_hourly_grid(pd.concat([ztrain, zval], ignore_index=True), cfg.step_features, symbols,
                             cfg.step_stride_bars)

    # static-feature moments: train rows only, rows whose six log features are all finite
    tr_logs = _log_static(train, cfg.static_log_features)
    fin = np.isfinite(tr_logs).all(axis=1)
    if not fin.any():
        raise ValueError("no train row has finite static log features")
    static_mean = tr_logs[fin].mean(axis=0)
    static_std = tr_logs[fin].std(axis=0, ddof=0)
    static_std = np.where(np.isfinite(static_std) & (static_std > 0), static_std, 1.0)
    static_names = [f"log_{c}" for c in cfg.static_log_features] + ["hour_sin", "hour_cos", "dow_sin", "dow_cos"] \
        + [f"sym_{s}" for s in symbols]

    def rowset(frame: pd.DataFrame, n_clip: int) -> RowSet:
        sym = pd.Categorical(frame["symbol"], categories=list(symbols)).codes.astype(np.int64)
        slot = _slot(frame["bar_id"].to_numpy(), cfg.step_stride_bars)
        g = slot - grid.g0
        static, static_ok = _static_matrix(frame, cfg, symbols, static_mean, static_std)
        y, lab = _label_arrays(frame, cfg.horizons)
        status = sequence_status(grid, sym, g, cfg.seq_len)
        meta = frame[["symbol", "bar_id", "close_time"]].copy()
        meta["split"] = frame["split"].astype(str).to_numpy() if "split" in frame.columns else ""
        return RowSet(meta.reset_index(drop=True), sym, g, static, static_ok, status, y, lab, n_clip)

    return TCNData(cfg, symbols, grid, step_mean, step_std, static_names, static_mean, static_std,
                   rowset(train, nc_train), rowset(val, nc_val),
                   clip_bounds(train, cfg.horizons, cfg.clip_lo_quantile, cfg.clip_hi_quantile, cfg.clip_margin))


def subsample_rows(rows: RowSet, n: int | None, rng: np.random.Generator) -> RowSet:
    """Random subset (seeded, sorted by position) of at most ``n`` *scorable* rows; ``None`` keeps all rows."""
    if n is None:
        return rows
    cand = np.flatnonzero(rows.trainable)
    if len(cand) > n:
        cand = np.sort(rng.choice(cand, size=int(n), replace=False))
    return rows.take(cand)


def data_report(data: TCNData) -> dict:
    """Counts of rows, dropped sequences (by cause), non-finite static vectors and usable labels per split/symbol."""
    rep: dict[str, Any] = {"seq_len": data.cfg.seq_len, "symbols": list(data.symbols),
                           "n_input_entries_clipped": {"train": data.train.n_clipped_inputs,
                                                       "val": data.val.n_clipped_inputs}}
    for name, rows in (("train", data.train), ("val", data.val)):
        per_sym: dict[str, Any] = {}
        for si, sym in enumerate(data.symbols):
            m = rows.sym == si
            st = rows.seq_status[m]
            ok = rows.ok[m]
            per_sym[sym] = {
                "n_rows": int(m.sum()),
                "n_static_nonfinite": int((~rows.static_ok[m]).sum()),
                "n_sequence_dropped": int((st != SEQ_OK).sum()),
                "sequence_dropped_by_cause": {SEQ_REASONS[c]: int((st == c).sum())
                                              for c in (SEQ_BEFORE_START, SEQ_ABSENT, SEQ_NAN_STEP)},
                "n_scorable": int(ok.sum()),
                "n_finite_static_but_sequence_dropped": int((rows.static_ok[m] & (st != SEQ_OK)).sum()),
                "n_labels_ok_among_scorable": {str(h): int((rows.label_ok[m][:, i] & ok).sum())
                                               for i, h in enumerate(data.cfg.horizons)},
            }
        rep[name] = per_sym
    return rep


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
class GenDropout(nn.Module):
    """Inverted dropout whose masks come from an explicit generator (``generator``), not the global RNG."""

    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = float(p)
        self.generator: torch.Generator | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        keep = 1.0 - self.p
        mask = torch.rand(x.shape, generator=self.generator, device=x.device, dtype=x.dtype) < keep
        return x * mask.to(x.dtype) / keep


class CausalConv1d(nn.Module):
    """1-D convolution with left zero padding ``(k-1) * dilation``: output step t depends on inputs <= t only."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class TemporalBlock(nn.Module):
    """Two causal dilated convolutions (ReLU, dropout) with a residual connection (1x1 conv if widths differ)."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(c_in, c_out, kernel_size, dilation)
        self.conv2 = CausalConv1d(c_out, c_out, kernel_size, dilation)
        self.drop1, self.drop2 = GenDropout(dropout), GenDropout(dropout)
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(F.relu(self.conv1(x)))
        h = self.drop2(F.relu(self.conv2(h)))
        res = x if self.down is None else self.down(x)
        return F.relu(h + res)


class QuantileTCN(nn.Module):
    """Shared causal TCN trunk + static vector -> monotone quantile read-outs for every horizon.

    ``forward(x_seq [B, F, L], static [B, D]) -> [B, n_horizons, n_levels]`` (log upper bounds, ascending in
    the level axis by construction: level i+1 = level i + softplus(gap_i) >= level i).
    """

    def __init__(self, n_step_features: int, n_static: int, cfg: TCNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        blocks: list[nn.Module] = []
        c_in = n_step_features
        for c_out, d in zip(cfg.channels, cfg.dilations):
            blocks.append(TemporalBlock(c_in, c_out, cfg.kernel_size, d, cfg.dropout))
            c_in = c_out
        self.encoder = nn.Sequential(*blocks)
        width = cfg.channels[-1] + n_static
        if cfg.head_hidden > 0:
            self.hidden: nn.Module = nn.Sequential(nn.Linear(width, cfg.head_hidden), nn.ReLU(),
                                                   GenDropout(cfg.dropout))
            width = cfg.head_hidden
        else:
            self.hidden = nn.Identity()
        self.out = nn.Linear(width, cfg.n_horizons * cfg.n_levels)

    def forward(self, x_seq: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x_seq)[:, :, -1]                    # representation at the origin step
        o = self.out(self.hidden(torch.cat([h, static], dim=1)))
        o = o.view(-1, self.cfg.n_horizons, self.cfg.n_levels)
        base = o[..., :1]
        if self.cfg.n_levels == 1:
            return base
        gaps = F.softplus(o[..., 1:])
        return torch.cat([base, base + torch.cumsum(gaps, dim=-1)], dim=-1)


def attach_dropout_generator(model: nn.Module, generator: torch.Generator | None) -> None:
    """Make every :class:`GenDropout` of ``model`` draw its masks from ``generator``."""
    for m in model.modules():
        if isinstance(m, GenDropout):
            m.generator = generator


def init_weights(model: QuantileTCN, generator: torch.Generator) -> None:
    """(Re)initialise every Conv1d/Linear from ``generator`` (He-uniform weights, fan-in uniform biases).

    Overwrites whatever the constructors drew, so the result depends on ``generator`` alone. The read-out
    layer is scaled by 0.1 so the initial predictions are close to the bias set by :func:`init_output_bias`.
    """
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu", generator=generator)
            fan_in = m.weight[0].numel()
            bound = 1.0 / math.sqrt(fan_in)
            with torch.no_grad():
                m.bias.uniform_(-bound, bound, generator=generator)
    with torch.no_grad():
        model.out.weight.mul_(0.1)


def init_output_bias(model: QuantileTCN, rows: RowSet) -> np.ndarray:
    """Set the read-out bias to the empirical train quantiles of ``log_y_H`` (a train-only data-driven start).

    Level 0 gets the quantile itself and every higher level the inverse softplus of the empirical gap to the
    level below. Returns the quantile table ``[n_horizons, n_levels]`` that was used.
    """
    cfg = model.cfg
    sel = rows.trainable
    table = np.zeros((cfg.n_horizons, cfg.n_levels))
    bias = np.zeros((cfg.n_horizons, cfg.n_levels))
    for i in range(cfg.n_horizons):
        v = rows.y[sel & rows.label_ok[:, i], i]
        table[i] = np.quantile(v, cfg.levels)
        bias[i, 0] = table[i, 0]
        for j in range(1, cfg.n_levels):
            gap = max(table[i, j] - table[i, j - 1], 1e-3)
            bias[i, j] = math.log(math.expm1(gap))
    with torch.no_grad():
        model.out.bias.copy_(torch.as_tensor(bias.reshape(-1), dtype=model.out.bias.dtype))
    return table


# ----------------------------------------------------------------------------------------------
# loss, early stopping
# ----------------------------------------------------------------------------------------------
def pinball_sums(q: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, levels: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked pinball sums per head: ``(sums [nH, nL], counts [nH])``.

    ``q [B, nH, nL]`` predicted quantiles, ``y [B, nH]`` targets, ``mask [B, nH]`` (True = label usable),
    ``levels [nL]``. Pinball loss ``max(tau d, (tau - 1) d)`` with ``d = y - q``.
    """
    d = y.unsqueeze(-1) - q
    loss = torch.maximum(levels * d, (levels - 1.0) * d)
    m = mask.unsqueeze(-1).to(loss.dtype)
    return (loss * m).sum(dim=0), mask.sum(dim=0).to(loss.dtype)


def pinball_objective(sums: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Sum over (horizon, level) of the mean pinball loss over usable rows (heads without rows contribute 0)."""
    return (sums / counts.clamp_min(1.0).unsqueeze(-1)).sum()


@dataclass
class EarlyStopper:
    """Stop after ``patience`` consecutive epochs without a (strictly, by ``min_delta``) better value.

    ``update(value)`` returns ``(improved, should_stop)``; a non-finite value never counts as an improvement.
    """

    patience: int
    min_delta: float = 0.0
    best: float = math.inf
    best_epoch: int = -1
    bad_epochs: int = 0
    epoch: int = -1

    def update(self, value: float) -> tuple[bool, bool]:
        self.epoch += 1
        improved = bool(math.isfinite(value) and value < self.best - self.min_delta)
        if improved:
            self.best, self.best_epoch, self.bad_epochs = float(value), self.epoch, 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience


# ----------------------------------------------------------------------------------------------
# device tensors, batching, fitting, prediction
# ----------------------------------------------------------------------------------------------
def pick_device(name: str = "auto") -> torch.device:
    """``auto`` = mps > cuda > cpu; otherwise the named device (``cpu``, ``mps``, ``cuda``)."""
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class DeviceRows:
    """A :class:`RowSet` plus the shared grid as tensors on one device (float32)."""

    grid: torch.Tensor            # [S*T, F]
    offsets: torch.Tensor         # [L] = -L+1 .. 0
    flat0: torch.Tensor           # [N] flat grid index of each origin
    static: torch.Tensor          # [N, D]
    y: torch.Tensor               # [N, nH]
    mask: torch.Tensor            # [N, nH] bool: scorable row AND label usable

    @staticmethod
    def build(data: TCNData, rows: RowSet, device: torch.device, grid: torch.Tensor | None = None
              ) -> DeviceRows:
        if grid is None:
            grid = grid_tensor(data, device)
        n_slots = data.grid.n_slots
        flat0 = rows.sym * n_slots + rows.g
        return DeviceRows(
            grid=grid,
            offsets=torch.arange(-data.cfg.seq_len + 1, 1, dtype=torch.int64, device=device),
            flat0=torch.as_tensor(flat0, dtype=torch.int64, device=device),
            static=torch.as_tensor(np.nan_to_num(rows.static, nan=0.0), dtype=torch.float32, device=device),
            y=torch.as_tensor(np.nan_to_num(rows.y, nan=0.0), dtype=torch.float32, device=device),
            mask=torch.as_tensor(rows.label_ok & rows.ok[:, None], dtype=torch.bool, device=device),
        )


def grid_tensor(data: TCNData, device: torch.device) -> torch.Tensor:
    """Flattened ``[S*T, F]`` float32 copy of the standardised grid on ``device`` (NaN -> 0 in absent cells)."""
    v = np.nan_to_num(data.grid.values, nan=0.0).astype(np.float32)
    return torch.as_tensor(v.reshape(-1, v.shape[-1]), device=device)


def make_batch(dr: DeviceRows, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(x [B, F, L], static [B, D], y [B, nH], mask [B, nH])`` for the rows ``idx`` (device index tensor).

    Gathers grid cells ``flat0 + (-L+1 .. 0)``: the origin step and the L-1 steps before it, nothing after.
    """
    pos = dr.flat0[idx].unsqueeze(1) + dr.offsets.unsqueeze(0)
    x = dr.grid[pos].transpose(1, 2).contiguous()
    return x, dr.static[idx], dr.y[idx], dr.mask[idx]


@dataclass
class FitResult:
    """Outcome of :func:`fit_tcn` (``model`` carries the best-validation weights, in eval mode)."""

    model: QuantileTCN
    curve: list[dict[str, Any]]
    best_epoch: int
    best_val_pinball: float
    stopped_early: bool
    epochs_run: int
    n_train_rows: int
    n_val_rows: int
    init_quantiles: np.ndarray
    best_state: dict[str, torch.Tensor]
    train_seconds: float


def _evaluate(model: QuantileTCN, dr: DeviceRows, idx: torch.Tensor, batch_size: int, levels: torch.Tensor
              ) -> tuple[float, np.ndarray]:
    """(val_pinball, per-head mean pinball [nH, nL]) over ``idx``; model switched to eval and restored."""
    was_training = model.training
    model.eval()
    nH, nL = model.cfg.n_horizons, model.cfg.n_levels
    sums = torch.zeros(nH, nL, device=levels.device)
    counts = torch.zeros(nH, device=levels.device)
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            x, s, y, m = make_batch(dr, idx[start:start + batch_size])
            ps, pc = pinball_sums(model(x, s), y, m, levels)
            sums += ps
            counts += pc
    model.train(was_training)
    per_head = (sums / counts.clamp_min(1.0).unsqueeze(-1)).cpu().numpy()
    return float(per_head.sum()), per_head


def fit_tcn(data: TCNData, train_rows: RowSet, val_rows: RowSet, cfg: TCNConfig, seed: int,
            device: torch.device, log: Callable[[str], None] | None = None) -> FitResult:
    """Train the pooled TCN with AdamW and pinball loss; early-stop on validation pinball; return the best model.

    Data order: a ``numpy.random.Generator`` seeded ``[seed, 0]`` draws one permutation of the training rows per
    epoch. Initialisation uses a CPU ``torch.Generator(seed)``; dropout masks a device generator
    (``seed + DROPOUT_SEED_OFFSET``). The global RNG is not used. ``val_pinball`` = sum over (horizon, level)
    of the mean validation pinball loss over usable rows (the same objective as the training loss).
    """
    say = log or (lambda s: None)
    tr_idx_np = np.flatnonzero(train_rows.trainable)
    va_idx_np = np.flatnonzero(val_rows.trainable)
    if len(tr_idx_np) == 0 or len(va_idx_np) == 0:
        raise ValueError(f"need trainable rows in both splits (train {len(tr_idx_np)}, val {len(va_idx_np)})")

    init_gen = torch.Generator().manual_seed(int(seed))
    drop_gen = torch.Generator(device=device).manual_seed(int(seed) + DROPOUT_SEED_OFFSET)
    rng = np.random.default_rng([int(seed), 0])

    model = QuantileTCN(len(cfg.step_features), len(data.static_names), cfg)
    init_weights(model, init_gen)
    init_q = init_output_bias(model, train_rows)
    model.to(device)
    attach_dropout_generator(model, drop_gen)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    levels = torch.as_tensor(cfg.levels, dtype=torch.float32, device=device)

    grid = grid_tensor(data, device)
    dtr = DeviceRows.build(data, train_rows, device, grid)
    dva = DeviceRows.build(data, val_rows, device, grid)
    va_idx = torch.as_tensor(va_idx_np, dtype=torch.int64, device=device)

    stopper = EarlyStopper(cfg.patience, cfg.min_delta)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    curve: list[dict[str, Any]] = []
    t_fit = time.perf_counter()
    nH, nL = cfg.n_horizons, cfg.n_levels
    stopped_early = False
    for epoch in range(cfg.max_epochs):
        t0 = time.perf_counter()
        model.train()
        perm = torch.as_tensor(tr_idx_np[rng.permutation(len(tr_idx_np))], dtype=torch.int64, device=device)
        sums = torch.zeros(nH, nL, device=device)
        counts = torch.zeros(nH, device=device)
        for start in range(0, len(perm), cfg.batch_size):
            x, s, y, m = make_batch(dtr, perm[start:start + cfg.batch_size])
            ps, pc = pinball_sums(model(x, s), y, m, levels)
            loss = pinball_objective(ps, pc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += ps.detach()
            counts += pc
        train_loss = float(pinball_objective(sums, counts).item())      # .item() synchronises the device
        t1 = time.perf_counter()
        val_pinball, per_head = _evaluate(model, dva, va_idx, cfg.eval_batch_size, levels)
        t2 = time.perf_counter()
        improved, stop = stopper.update(val_pinball)
        if improved:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row: dict[str, Any] = {"epoch": epoch, "train_pinball": train_loss, "val_pinball": val_pinball,
                               "best": bool(improved), "train_seconds": t1 - t0, "val_seconds": t2 - t1}
        for i, h in enumerate(cfg.horizons):
            for j, q in enumerate(cfg.levels):
                row[f"val_pinball_h{h}_q{q:g}"] = float(per_head[i, j])
        curve.append(row)
        say(f"epoch {epoch:3d}  train {train_loss:.5f}  val {val_pinball:.5f}{'  *' if improved else ''}  "
            f"({t1 - t0:.1f}s train, {t2 - t1:.1f}s val)")
        if stop:
            stopped_early = True
            say(f"early stop: no improvement for {cfg.patience} epochs (best epoch {stopper.best_epoch})")
            break
    model.load_state_dict(best_state)
    model.eval()
    attach_dropout_generator(model, None)
    return FitResult(model, curve, stopper.best_epoch, stopper.best, stopped_early, len(curve),
                     len(tr_idx_np), len(va_idx_np), init_q, best_state, time.perf_counter() - t_fit)


def predict_log_bounds(model: QuantileTCN, data: TCNData, rows: RowSet, device: torch.device,
                       batch_size: int = 1024) -> np.ndarray:
    """Predicted log upper bounds ``[N, n_horizons, n_levels]`` (float64); NaN for rows that are not scorable."""
    model.eval()
    nH, nL = model.cfg.n_horizons, model.cfg.n_levels
    out = np.full((len(rows), nH, nL), np.nan, dtype=np.float64)
    idx_np = np.flatnonzero(rows.ok)
    if len(idx_np) == 0:
        return out
    dr = DeviceRows.build(data, rows, device)
    idx = torch.as_tensor(idx_np, dtype=torch.int64, device=device)
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            sl = idx[start:start + batch_size]
            x, s, _, _ = make_batch(dr, sl)
            out[idx_np[start:start + batch_size]] = model(x, s).cpu().double().numpy()
    return out


# ----------------------------------------------------------------------------------------------
# outputs: base-prediction table, summary, checkpoint
# ----------------------------------------------------------------------------------------------
def predictions_table(meta: pd.DataFrame, b: np.ndarray, horizons: Sequence[int], levels: Sequence[float],
                      model: str = MODEL_NAME, seed: int = 0) -> pd.DataFrame:
    """Long base-prediction table (the cross-model contract).

    Columns: symbol (str), bar_id (int64), close_time, horizon (int64), level (float64), model (str),
    seed (int64), b (float64; NaN when the model could not score the origin), split (str). One row per
    origin x horizon x level, sorted by (symbol, horizon, level, bar_id).
    """
    meta = meta.reset_index(drop=True)
    parts = []
    for i, h in enumerate(horizons):
        for j, q in enumerate(levels):
            parts.append(pd.DataFrame({
                "symbol": meta["symbol"].astype(str).to_numpy(),
                "bar_id": meta["bar_id"].to_numpy(dtype=np.int64),
                "close_time": meta["close_time"],
                "horizon": np.full(len(meta), int(h), dtype=np.int64),
                "level": np.full(len(meta), float(q), dtype=np.float64),
                "model": model,
                "seed": np.full(len(meta), int(seed), dtype=np.int64),
                "b": b[:, i, j].astype(np.float64),
                "split": meta["split"].astype(str).to_numpy(),
            }))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["symbol", "horizon", "level", "bar_id"], kind="stable").reset_index(drop=True)


def summarize_base(meta: pd.DataFrame, b: np.ndarray, active: np.ndarray, y: np.ndarray, label_ok: np.ndarray,
                   horizons: Sequence[int], levels: Sequence[float], model: str = MODEL_NAME) -> list[dict]:
    """Per (model, horizon, level, split[, symbol]) summary of an emitted base.

    ``b_hat`` = max |log_y_H - b| and ``exceedance`` = fraction of ``log_y_H > b`` over rows with a finite b
    and a usable (non-void, finite) label, i.e. the uncalibrated coverage complement of the emitted (clipped)
    bound; ``n_clip_active`` counts rows where the clip changed b. ``symbol`` is ``"ALL"`` for the pooled rows.
    """
    rows: list[dict] = []
    split = meta["split"].astype(str).to_numpy()
    symbol = meta["symbol"].astype(str).to_numpy()
    for sp in sorted(set(split)):
        for sy in ["ALL", *sorted(set(symbol))]:
            sel = (split == sp) & ((symbol == sy) if sy != "ALL" else True)
            for i, h in enumerate(horizons):
                for j, q in enumerate(levels):
                    bb = b[sel, i, j]
                    ok = label_ok[sel, i] & np.isfinite(bb)
                    yy = y[sel, i]
                    n = int(ok.sum())
                    rows.append({
                        "model": model, "horizon": int(h), "level": float(q), "split": sp, "symbol": sy,
                        "n_scored": n,
                        "n_label_ok": int(label_ok[sel, i].sum()),
                        "n_b_nan_with_label": int((label_ok[sel, i] & ~np.isfinite(bb)).sum()),
                        "b_hat": float(np.max(np.abs(yy[ok] - bb[ok]))) if n else None,
                        "exceedance": float(np.mean(yy[ok] > bb[ok])) if n else None,
                        "n_clip_active": int(active[sel, i, j].sum()),
                    })
    return rows


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_checkpoint(path: str | Path, fit: FitResult, data: TCNData, seed: int, extra: Mapping[str, Any] | None = None
                    ) -> None:
    """Save the best weights with everything needed to rebuild the model and its input pipeline."""
    cfg = asdict(data.cfg)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in fit.best_state.items()},
        "config": _jsonable(cfg),
        "n_step_features": len(data.cfg.step_features),
        "n_static": len(data.static_names),
        "static_names": list(data.static_names),
        "symbols": list(data.symbols),
        "step_mean": data.step_mean.tolist(), "step_std": data.step_std.tolist(),
        "static_mean": data.static_mean.tolist(), "static_std": data.static_std.tolist(),
        "clip_bounds": {str(h): list(v) for h, v in data.clip_bounds.items()},
        "seed": int(seed), "best_epoch": int(fit.best_epoch), "best_val_pinball": float(fit.best_val_pinball),
        "extra": _jsonable(dict(extra or {})),
    }
    torch.save(payload, Path(path))


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[QuantileTCN, dict]:
    """Rebuild the model from :func:`save_checkpoint` output; returns ``(model in eval mode, payload)``."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    raw = dict(payload["config"])
    for k in ("horizons", "levels", "step_features", "static_log_features", "channels", "dilations"):
        raw[k] = tuple(raw[k])
    model = QuantileTCN(int(payload["n_step_features"]), int(payload["n_static"]), TCNConfig(**raw))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def with_overrides(cfg: TCNConfig, **kw: Any) -> TCNConfig:
    """``dataclasses.replace`` that re-validates (used for the --quick / --epochs overrides)."""
    return replace(cfg, **kw)
