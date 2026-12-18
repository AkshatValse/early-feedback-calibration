"""Sealed test-set guard (CLAUDE.md rule 1): path predicate, access assertion and a checked bars loader.

The test period (first day of the configured ``test`` split onward; 2024-01-01 UTC in configs/base.yaml) is
sealed. Nothing but scripts/final_eval.py, run with the environment variable ``EVF_FINAL_EVAL=1``, may read
it. This module gives every consumer of the processed data the same three checks:

* :func:`is_sealed_path` -- a pure predicate on a path: True when a component equal to ``test`` (the sealed
  sub-directory, :data:`SEALED_SUBDIR`) lies under a ``processed`` component, or when the file name starts
  with ``test``. Both the path as given and its resolved absolute form are checked, so a relative path
  inside a sealed working directory and a symlink into the sealed directory are both caught. Component
  comparisons ignore case (macOS file systems do too).
* :func:`assert_not_sealed` -- raises :class:`SealedDataError` (a ``PermissionError``) for a sealed path
  unless the final-evaluation override is set.
* :func:`load_bars_before_sealed` -- reads a per-bar series parquet (``data/processed/bars_*.parquet``
  from scripts/build_dataset.py) and raises unless every row's ``close_time`` is before the sealed cutoff
  derived from the config, again unless the override is set.
* :func:`sealed_cutoff` -- the cutoff itself: UTC midnight of ``cfg['splits']['test'][0]``.

The override is the exact string ``"1"``; anything else (unset, ``"0"``, ``"true"``) keeps the seal.
Dependencies: pandas only (``pandas.read_parquet`` uses the pyarrow engine already required by the project).
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import Any

import pandas as pd

#: Name of the sealed sub-directory under the processed data directory (``data/processed/test/``).
SEALED_SUBDIR = "test"
#: The directory component under which a ``test`` component marks a sealed path.
PROCESSED_DIR = "processed"
#: Environment variable and the exact value that lifts the seal (scripts/final_eval.py only).
FINAL_EVAL_ENV = "EVF_FINAL_EVAL"
FINAL_EVAL_VALUE = "1"
#: Column of a bars parquet that is checked against the cutoff.
CLOSE_TIME_COLUMN = "close_time"


class SealedDataError(PermissionError):
    """Raised when sealed test-period data would be read without the final-evaluation override."""


def final_eval_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """True iff ``EVF_FINAL_EVAL`` is exactly ``"1"`` in ``environ`` (default: ``os.environ``)."""
    env = os.environ if environ is None else environ
    return env.get(FINAL_EVAL_ENV) == FINAL_EVAL_VALUE


def _parts_are_sealed(parts: tuple[str, ...]) -> bool:
    """The component rule: a ``test`` component after a ``processed`` component (case-insensitive)."""
    under_processed = False
    for part in parts:
        low = part.lower()
        if low == PROCESSED_DIR:
            under_processed = True
        elif under_processed and low == SEALED_SUBDIR:
            return True
    return False


def is_sealed_path(path: str | os.PathLike[str]) -> bool:
    """True if ``path`` points into the sealed test set.

    Sealed: under a ``processed`` directory, any path component equals ``test`` (``data/processed/test/...``)
    or the file name (last component) starts with ``test`` (``data/processed/test.parquet``). Files outside a
    ``processed`` directory are never sealed, so ``results/test_manifest.json`` (metadata: sha256 and row
    count of the sealed file, no data) and ``tests/...`` are not flagged. The path as given and its resolved
    absolute form (symlinks followed where they exist; no error if the path does not exist) are both
    checked. The predicate never reads file contents.
    """
    given = PurePath(path)
    candidates: list[PurePath] = [given]
    try:
        candidates.append(Path(path).resolve())
    except (OSError, RuntimeError):      # unreadable / looping symlinks: judge the path as given
        pass
    for cand in candidates:
        parts_lower = [part.lower() for part in cand.parts]
        if "processed" not in parts_lower:
            continue
        if cand.name.lower().startswith(SEALED_SUBDIR) or _parts_are_sealed(cand.parts):
            return True
    return False


def assert_not_sealed(path: str | os.PathLike[str]) -> None:
    """Raise :class:`SealedDataError` if ``path`` is sealed and ``EVF_FINAL_EVAL`` is not ``"1"``."""
    if is_sealed_path(path) and not final_eval_enabled():
        raise SealedDataError(
            f"{os.fspath(path)} lies in the sealed test set (CLAUDE.md rule 1); only scripts/final_eval.py "
            f"with {FINAL_EVAL_ENV}={FINAL_EVAL_VALUE} may read it"
        )


def _as_utc(value: Any, where: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts is pd.NaT:
        raise ValueError(f"{where}: not a timestamp: {value!r}")
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def sealed_cutoff(cfg: Mapping[str, Any]) -> pd.Timestamp:
    """UTC midnight starting the sealed split: ``cfg['splits']['test'][0]`` (a calendar date).

    Raises ``KeyError`` when the config has no ``splits.test`` range and ``ValueError`` when the start is
    not a calendar date at midnight UTC (the same rule as evf.splits.parse_splits).
    """
    try:
        start = cfg["splits"][SEALED_SUBDIR][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise KeyError(f"config has no splits.{SEALED_SUBDIR} range; the sealed cutoff is undefined") from exc
    ts = _as_utc(start, f"splits.{SEALED_SUBDIR}[0]")
    if ts != ts.normalize():
        raise ValueError(f"splits.{SEALED_SUBDIR}[0] must be a calendar date at midnight UTC, got {start!r}")
    return ts


def load_bars_before_sealed(path: str | os.PathLike[str], cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Read a bars parquet and check that no row has ``close_time`` at or after the sealed cutoff.

    The path must not be sealed (:func:`assert_not_sealed`) and the file must have a ``close_time`` column
    (naive timestamps are taken as UTC). A row with ``close_time >= sealed_cutoff(cfg)`` raises
    :class:`SealedDataError` unless ``EVF_FINAL_EVAL == "1"``. Returns the frame unchanged (never
    truncated: a file that violates the seal is a build bug, not something to silently trim).
    """
    path = Path(path)
    assert_not_sealed(path)
    cutoff = sealed_cutoff(cfg)
    frame = pd.read_parquet(path)
    if CLOSE_TIME_COLUMN not in frame.columns:
        raise KeyError(f"{path}: bars file lacks a {CLOSE_TIME_COLUMN!r} column")
    close = frame[CLOSE_TIME_COLUMN]
    if not pd.api.types.is_datetime64_any_dtype(close):
        raise TypeError(f"{path}: {CLOSE_TIME_COLUMN!r} must be datetime64, got {close.dtype}")
    close = close.dt.tz_localize("UTC") if close.dt.tz is None else close.dt.tz_convert("UTC")
    n_sealed = int((close >= cutoff).sum())
    if n_sealed and not final_eval_enabled():
        raise SealedDataError(
            f"{path}: {n_sealed} row(s) have {CLOSE_TIME_COLUMN} >= sealed cutoff {cutoff.isoformat()} "
            f"(CLAUDE.md rule 1); only scripts/final_eval.py with {FINAL_EVAL_ENV}={FINAL_EVAL_VALUE} may read them"
        )
    return frame
