"""Shared glue for the Phase 2 simulation scripts (sim_study, null_study, power_estimate).

One *panel* is a (DGP family, seed, horizon, level) combination: it owns one simulated path, one set of
hourly origins shared by every base and calibrator, the oracle log bound at those origins, the
misspecified bases, the regime label of every origin and the DGP's shift events in the ``metrics``
convention. One *cell* is a panel x base x ``CalibratorSpec``; ``run_calibrator`` runs it through
``evf.calibration.run_series`` with ``finalize_tail=True`` and returns the per-forecast table in the
``evf.metrics`` convention (``forecast_table`` columns plus ``partial``, ``miss_known``, ``in_eval``,
``oracle_log_upper``).

Conventions
- ``alpha = 1 - level`` is the nominal miss rate; ``K = pending_count(horizon, stride)``.
- Windows are K-dependent (ADR-004): ``W = K + window_offset`` for every window correction.
- The arm name is ``integrator/correction`` with ``[off]`` appended when ``use_early`` is False.
- Origins start at the first stride multiple >= ``fit_end_bar`` (the end of the pre-shift fit period), so
  ``base_fitted_pre_shift`` never sees a bar after an origin and every base shares the same origins.
  Origins issued before ``fit_end_bar + burnin_days`` carry ``in_eval = False`` (calibrator warm-up; kept in
  the parquet, excluded from the summary metrics; Lemma 1 checks use every forecast).
- Events for the metrics: ``up``/``down`` keep their kind; a single-bar ``jump``/``spike`` is an upward
  shock for the pending forecasts and is mapped to kind ``up``.
- Every stochastic step takes an explicit ``numpy.random.Generator`` or a seed; the schedule, innovation
  and oracle streams are those of ``evf.sim`` (``[seed, 1]``, ``[seed, 2]``, ``[seed, 3]``); the persistence
  oracle (D6 robustness, ``clairvoyant=False``) uses ``[seed, PERSIST_ORACLE_STREAM]``.

Channels of early feedback (the 2 x 2 decomposition behind the ``use_early`` switch)
Early confirmation of a miss can enter the calibrator through two channels: the integrator credit
(``when_known`` credits a confirmed miss at detection, ``delayed`` at the horizon) and the window counts
(``_known_miss`` counts an early-confirmed pending forecast as a miss). ``use_early=False`` masks BOTH:
the credit waits for the horizon and the window sees resolved misses only. With one switch the grid
therefore spans three of the four cells:

    neither      when_known/X[off]   (== delayed/X with use_early=False, at every K)
    window only  delayed/X           (delayed integrator; the window still counts early confirmations)
    both         when_known/X

"integrator early, window resolved-only" is NOT expressible with the single switch. Identities used as
gate checks: at K = 0 nothing is pending at an issue, so delayed/X == when_known/X == when_known/X[off]
for every X; at every K ``when_known/none[off]`` equals ``delayed/none`` bit for bit (no window, so the
switch only masks the credit timing, which the delayed integrator already does) -- a sanity twin.

Bake-off budget (ADR-004; CLAUDE.md rule 4: equal tuning budget per family)
The full grid is deliberately unequal across arms (the tau > 0 / soft dead-band configurations of the gated
families are the M0 robustness sweep). The selection in ``scripts/select_rule.py`` is restricted to the
``bakeoff`` subset of the study config: every window family enters eta x window_offset x kappa
configurations (gated families at the hard dead-band with tau = 0 only), and the 'none' families, whose only
factor is eta, enter a matching eta grid of the same size (``bakeoff.eta_none``). ``family_sizes`` reports
the per-family counts; ``tests/test_sim_runner.py`` asserts they are equal under the configured rule.

DGP entries. ``cfg['dgps']`` names entries of ``cfg['regimes']``; an entry may carry ``family`` (the
``evf.sim`` regime family it is built on, default: the entry name) and ``sim`` (SimConfig overrides, e.g.
the high-persistence GARCH variant ``step_up_hp``); ``PanelSpec.dgp`` holds the entry name and is written
to the ``family`` column of every output row (``regime_family`` holds the sim family).
"""
from __future__ import annotations

import itertools
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from evf import sim as S
from evf.calibration import (
    CORRECTIONS,
    DEADBANDS,
    INTEGRATORS,
    pending_count,
    run_series,
)
from evf.metrics import forecast_table

__all__ = [
    "BASES",
    "DEFAULT_BAKEOFF",
    "DEFAULT_GRID",
    "PERSIST_ORACLE_STREAM",
    "TAU_CORRECTIONS",
    "WINDOW_CORRECTIONS",
    "CalibratorSpec",
    "Panel",
    "PanelSpec",
    "RunResult",
    "bakeoff_grid",
    "bakeoff_specs",
    "base_meta",
    "build_panel",
    "calibrator_grid",
    "cell_keys",
    "deep_merge",
    "dgp_family",
    "family_sizes",
    "fit_end_bar",
    "git_sha",
    "in_subset",
    "lemma1_check",
    "load_study_config",
    "make_run_dir",
    "make_sim_config",
    "metric_events",
    "panel_origins",
    "regime_cfg_for",
    "run_calibrator",
    "sim_cfg_for",
    "spec_from_row",
    "write_meta",
]

BASES = ("oracle", "const", "fitted_pre_shift", "lagged_rv")
WINDOW_CORRECTIONS = ("resolved", "naive", "gated", "gated_resolved", "expected")
TAU_CORRECTIONS = ("gated", "gated_resolved")
PERSIST_ORACLE_STREAM = 7          # Monte Carlo stream of the persistence oracle ([seed, 7]; evf.sim uses 1-3)
# Regime-entry keys that are not RegimeSpec fields (see the module docstring, "DGP entries").
_DGP_ENTRY_KEYS = ("family", "sim")
DEFAULT_GRID: dict = {
    "arms": [
        {"integrator": "delayed", "correction": "none"},
        {"integrator": "when_known", "correction": "none"},
        {"integrator": "delayed", "correction": "resolved"},
        {"integrator": "delayed", "correction": "naive"},
        {"integrator": "delayed", "correction": "gated"},
        {"integrator": "when_known", "correction": "gated"},
        {"integrator": "delayed", "correction": "gated_resolved"},
        {"integrator": "when_known", "correction": "gated_resolved"},
        {"integrator": "delayed", "correction": "expected"},
        {"integrator": "when_known", "correction": "expected"},
        {"integrator": "when_known", "correction": "none", "use_early": False},
        {"integrator": "when_known", "correction": "gated", "use_early": False},
        {"integrator": "when_known", "correction": "gated_resolved", "use_early": False},
        {"integrator": "when_known", "correction": "expected", "use_early": False},
    ],
    "eta": [0.01, 0.02, 0.05],
    "window_offset": [24, 72],
    "kappa": [1.0, 2.0],
    "tau": [0.0, 0.01, 0.02],
    "deadband": ["hard", "soft"],
    "cmax": 0.5,
    "soft_at_tau0": False,
}
# Equal-budget rule of the ADR-004 bake-off for DEFAULT_GRID (configs/sim_study.yaml carries the same under
# `bakeoff`): 12 configurations per family = eta (3) x window_offset (2) x kappa (2) for the window families
# (gated families: hard dead-band, tau = 0), and a 12-point eta grid for the 'none' families.
DEFAULT_BAKEOFF: dict = {
    "budget": 12,
    "families": ["delayed/none", "when_known/none", "delayed/resolved", "delayed/naive", "delayed/gated",
                 "when_known/gated", "delayed/gated_resolved", "when_known/gated_resolved", "delayed/expected",
                 "when_known/expected"],
    "restrict": {"tau": [0.0], "deadband": ["hard"]},
    "eta_none": [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15, 0.2],
}


# ------------------------------------------------------------------------------------ calibrator grid
@dataclass(frozen=True)
class CalibratorSpec:
    """One calibrator configuration of the grid (window given as an offset from K, ADR-004)."""

    integrator: str
    correction: str
    eta: float
    use_early: bool = True
    window_offset: int = 0      # W = K + window_offset for window corrections; unused (0) for 'none'
    kappa: float = 1.0
    tau: float = 0.0
    deadband: str = "hard"
    cmax: float = 0.5

    def __post_init__(self) -> None:
        if self.integrator not in INTEGRATORS or self.correction not in CORRECTIONS:
            raise ValueError(f"unknown integrator/correction {self.integrator}/{self.correction}")
        if self.deadband not in DEADBANDS:
            raise ValueError(f"deadband must be one of {DEADBANDS}")
        if not self.eta > 0 or self.kappa <= 0 or self.tau < 0 or not self.cmax > 0:
            raise ValueError("need eta > 0, kappa > 0, tau >= 0, cmax > 0")
        if self.has_window and self.window_offset < 1:
            raise ValueError("window corrections need window_offset >= 1 (W = K + offset must hold resolved forecasts)")

    @property
    def has_window(self) -> bool:
        return self.correction != "none"

    @property
    def arm(self) -> str:
        """'integrator/correction', plus '[off]' when early information is masked (negative-control twin)."""
        return f"{self.integrator}/{self.correction}" + ("" if self.use_early else "[off]")

    @property
    def label(self) -> str:
        """Human-readable configuration for tables and figure legends."""
        s = f"{self.arm} eta={self.eta:g}"
        if self.has_window:
            s += f" W=K+{self.window_offset} kappa={self.kappa:g}"
            if self.correction in TAU_CORRECTIONS:
                s += f" tau={self.tau:g} {self.deadband}"
        return s

    def window(self, K: int) -> int:
        """W = K + window_offset for window corrections; a harmless K + 1 for 'none' (never read)."""
        return K + self.window_offset if self.has_window else K + 1

    def calibrator_kwargs(self, alpha: float, horizon: int, K: int) -> dict:
        """Keyword arguments for ``EarlyFeedbackCalibrator`` / ``run_series``."""
        return dict(alpha=float(alpha), horizon=int(horizon), eta=float(self.eta), integrator=self.integrator,
                    correction=self.correction, window=int(self.window(K)), kappa=float(self.kappa),
                    tau=float(self.tau), cmax=float(self.cmax), use_early=bool(self.use_early),
                    deadband=self.deadband)

    def reference(self) -> CalibratorSpec:
        """The c == 0 reference of this configuration: delayed/none at the same eta."""
        return CalibratorSpec("delayed", "none", self.eta, cmax=self.cmax)

    def resolved_reference(self) -> CalibratorSpec:
        """D3 reference: delayed/resolved at the same (eta, W, kappa); delayed/none for arms without a window."""
        if not self.has_window:
            return self.reference()
        return CalibratorSpec("delayed", "resolved", self.eta, window_offset=self.window_offset, kappa=self.kappa,
                              cmax=self.cmax)

    def key(self) -> dict:
        """Cell-key columns describing this configuration."""
        return {"arm": self.arm, "integrator": self.integrator, "correction": self.correction,
                "use_early": bool(self.use_early), "eta": float(self.eta),
                "window_offset": int(self.window_offset) if self.has_window else 0,
                "kappa": float(self.kappa) if self.has_window else float("nan"),
                "tau": float(self.tau) if self.correction in TAU_CORRECTIONS else float("nan"),
                "deadband": self.deadband if self.correction in TAU_CORRECTIONS else "",
                "cmax": float(self.cmax) if self.has_window else 0.0}


def spec_from_row(row: Mapping) -> CalibratorSpec:
    """Rebuild a CalibratorSpec from a summary / forecast row written by ``CalibratorSpec.key``."""
    corr = str(row["correction"])
    cmax = row["cmax"] if "cmax" in row else float("nan")
    cmax = float(DEFAULT_GRID["cmax"]) if corr == "none" or not np.isfinite(cmax) or cmax <= 0 else float(cmax)
    kw = dict(integrator=str(row["integrator"]), correction=corr, eta=float(row["eta"]),
              use_early=bool(row["use_early"]), cmax=cmax)
    if corr != "none":
        kw.update(window_offset=int(row["window_offset"]), kappa=float(row["kappa"]))
    if corr in TAU_CORRECTIONS:
        kw.update(tau=float(row["tau"]), deadband=str(row["deadband"]))
    return CalibratorSpec(**kw)


def calibrator_grid(grid: Mapping | None = None) -> list[CalibratorSpec]:
    """Expand a grid mapping (keys as in ``DEFAULT_GRID``) into the list of distinct configurations.

    'none' arms vary over eta only (over ``eta_none`` when that key is given: the bake-off's matching eta grid,
    see ``bakeoff_grid``); resolved / naive / expected over eta x window_offset x kappa; gated and
    gated_resolved additionally over tau x deadband. ``soft`` at tau = 0 equals ``hard`` exactly and is
    skipped unless ``soft_at_tau0`` is true. Order is deterministic (arms, then the factors in that order).
    """
    g = dict(DEFAULT_GRID)
    g.update(grid or {})
    etas = [float(e) for e in g["eta"]]
    etas_none = sorted({float(e) for e in g.get("eta_none") or etas})
    offs = [int(w) for w in g["window_offset"]]
    kappas = [float(k) for k in g["kappa"]]
    taus = [float(t) for t in g["tau"]]
    dbs = list(g["deadband"])
    cmax = float(g["cmax"])
    out: list[CalibratorSpec] = []
    for arm in g["arms"]:
        integ, corr = arm["integrator"], arm["correction"]
        use_early = bool(arm.get("use_early", True))
        if corr == "none":
            out.extend(CalibratorSpec(integ, corr, e, use_early, cmax=cmax) for e in etas_none)
            continue
        for e, w, k in itertools.product(etas, offs, kappas):
            if corr in TAU_CORRECTIONS:
                for t, d in itertools.product(taus, dbs):
                    if t == 0.0 and d == "soft" and not g.get("soft_at_tau0", False):
                        continue
                    out.append(CalibratorSpec(integ, corr, e, use_early, w, k, t, d, cmax))
            else:
                out.append(CalibratorSpec(integ, corr, e, use_early, w, k, 0.0, "hard", cmax))
    if len(set(out)) != len(out):
        raise ValueError("grid expansion produced duplicate configurations")
    return out


def bakeoff_grid(cfg: Mapping) -> dict:
    """The study's calibrator grid with the bake-off's ``eta_none`` merged in (``cfg['calibrators']`` plus
    ``cfg['bakeoff']['eta_none']`` when present), i.e. the mapping ``calibrator_grid`` expands so that the
    'none' families are run on their budget-matching eta grid as well as every other configuration."""
    g = dict(cfg.get("calibrators") or {})
    bo = cfg.get("bakeoff") or {}
    if bo.get("eta_none"):
        g["eta_none"] = sorted({float(e) for e in g.get("eta", DEFAULT_GRID["eta"])}
                               | {float(e) for e in bo["eta_none"]})
    return g


def bakeoff_specs(grid: Mapping | None = None, bakeoff: Mapping | None = None) -> list[CalibratorSpec]:
    """The configurations entered in the ADR-004 bake-off: those of ``calibrator_grid(grid)`` whose arm is in
    ``bakeoff['families']``, restricted by ``bakeoff['restrict']`` (an ``in_subset`` mapping, e.g. the hard
    dead-band at tau = 0 for the gated families) and, for 'none' arms, to eta in ``bakeoff['eta_none']``
    (when given). ``bakeoff`` defaults to ``DEFAULT_BAKEOFF``."""
    bo = dict(DEFAULT_BAKEOFF if bakeoff is None else bakeoff)
    fams = set(bo.get("families") or DEFAULT_BAKEOFF["families"])
    restrict = bo.get("restrict") or {}
    eta_none = {float(e) for e in bo["eta_none"]} if bo.get("eta_none") else None
    out = []
    for s in calibrator_grid(grid):
        if s.arm not in fams or not in_subset(s, restrict):
            continue
        if not s.has_window and eta_none is not None and s.eta not in eta_none:
            continue
        out.append(s)
    return out


def family_sizes(grid: Mapping | None = None, bakeoff: Mapping | None = None) -> dict[str, int]:
    """Number of configurations per family (arm). Without ``bakeoff`` this counts the full expansion of
    ``grid`` (deliberately unequal: the tau > 0 / soft configurations are the robustness sweep); with a
    ``bakeoff`` mapping (or ``bakeoff=DEFAULT_BAKEOFF``) it counts the bake-off subset, which must be equal
    across the families entered in the selection (CLAUDE.md rule 4)."""
    specs = calibrator_grid(grid) if bakeoff is None else bakeoff_specs(grid, bakeoff)
    out: dict[str, int] = {}
    for s in specs:
        out[s.arm] = out.get(s.arm, 0) + 1
    return out


# ----------------------------------------------------------------------------------------- panels
@dataclass(frozen=True)
class PanelSpec:
    family: str
    seed: int
    horizon: int
    level: float
    stride: int = 12
    dgp: str = ""                   # name of the DGP entry in the study config; defaults to `family`

    def __post_init__(self) -> None:
        if self.family not in S.FAMILIES:
            raise ValueError(f"unknown family {self.family!r}")
        if not 0.5 < self.level < 1:
            raise ValueError("level is the quantile level 1 - alpha, e.g. 0.90")
        if self.horizon < 1 or self.stride < 1:
            raise ValueError("horizon and stride must be >= 1")
        if not self.dgp:
            object.__setattr__(self, "dgp", self.family)

    @property
    def alpha(self) -> float:
        return 1.0 - self.level

    @property
    def K(self) -> int:
        return pending_count(self.horizon, self.stride)


@dataclass
class Panel:
    """Everything the calibrator configurations of one (family, seed, horizon, level) share."""

    spec: PanelSpec
    cfg: S.SimConfig
    path: dict
    origins: np.ndarray
    fit_end_bar: int
    eval_mask: np.ndarray           # per origin: inside the evaluation period
    regime: np.ndarray              # per origin: regime label of the origin bar
    events: pd.DataFrame            # metric events: columns bar, kind
    oracle_log_upper: np.ndarray    # per origin
    bases: dict[str, np.ndarray] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    oracle_persist_log_upper: np.ndarray | None = None   # persistence oracle (clairvoyant=False), D6 robustness

    @property
    def x(self) -> np.ndarray:
        return self.path["x"]

    @property
    def K(self) -> int:
        return self.spec.K

    @property
    def alpha(self) -> float:
        return self.spec.alpha


def make_sim_config(family: str, seed: int, n_days: int, sim_cfg: Mapping | None = None,
                    regime_cfg: Mapping | None = None) -> S.SimConfig:
    """SimConfig for ``family`` from YAML-style mappings (``sim_cfg``: SimConfig fields except seed / n_days /
    regime; ``regime_cfg``: RegimeSpec fields, lists converted to tuples)."""
    rk = {k: (tuple(v) if isinstance(v, list) else v) for k, v in dict(regime_cfg or {}).items()}
    rk["family"] = family
    sk = {k: v for k, v in dict(sim_cfg or {}).items() if k not in ("seed", "n_days", "regime")}
    return S.SimConfig(n_days=int(n_days), seed=int(seed), regime=S.RegimeSpec(**rk), **sk)


def fit_end_bar(path: Mapping, fit_days: float) -> int:
    """End of the pre-shift fit period: ``fit_days`` into the path, but before the first event of the calendar."""
    cfg = path["cfg"]
    end = int(round(fit_days * cfg.bars_per_day))
    ev = path["events"]
    if len(ev):
        end = min(end, int(ev["start_bar"].min()) - 1)
    if end < 1:
        raise ValueError("fit period is empty: the first event starts at bar 0 or fit_days <= 0")
    return end


def panel_origins(n_bars: int, horizon: int, stride: int, first_bar: int) -> np.ndarray:
    """Hourly origins starting at the first stride multiple >= first_bar, with room for the target."""
    first = int(math.ceil(first_bar / stride) * stride)
    return S.hourly_origins(n_bars, horizon, stride, first=first)


def metric_events(events: pd.DataFrame) -> pd.DataFrame:
    """DGP events (type, start_bar, ...) -> metrics events (bar, kind); jump / spike count as 'up'."""
    if len(events) == 0:
        return pd.DataFrame({"bar": pd.Series(dtype=np.int64), "kind": pd.Series(dtype=object)})
    kind = events["type"].map({"up": "up", "down": "down", "jump": "up", "spike": "up"})
    if kind.isna().any():
        raise ValueError(f"unknown event type in {sorted(set(events['type']))}")
    out = pd.DataFrame({"bar": events["start_bar"].astype(np.int64).to_numpy(), "kind": kind.to_numpy()})
    return out.sort_values("bar", kind="stable").reset_index(drop=True)


def base_log_upper(name: str, panel: Panel, base_cfg: Mapping | None = None) -> np.ndarray:
    """One of the bases of ``BASES`` at the panel's origins (the oracle is the panel's oracle bound)."""
    bc = dict(base_cfg or {})
    p, o, H, lvl, cfg = panel.path, panel.origins, panel.spec.horizon, panel.spec.level, panel.cfg
    if name == "oracle":
        return panel.oracle_log_upper.copy()
    if name == "const":
        return S.base_const(p, o, H, lvl, calm_sigma2=cfg.sigma2_calm, mult=float(bc.get("mult", 1.5)))
    if name == "fitted_pre_shift":
        return S.base_fitted_pre_shift(p, o, H, lvl, fit_end_bar=panel.fit_end_bar)
    if name == "lagged_rv":
        return S.base_lagged_rv(p, o, H, lvl, lookback_bars=int(bc.get("lookback_bars", 288)),
                                quantile_mult=float(bc.get("quantile_mult", 1.5)))
    raise ValueError(f"unknown base {name!r}; choose from {BASES}")


def build_panel(spec: PanelSpec, n_days: int, sim_cfg: Mapping | None = None, regime_cfg: Mapping | None = None,
                bases: Iterable[str] = BASES, base_cfg: Mapping | None = None, fit_days: float = 20.0,
                burnin_days: float = 10.0, n_mc: int = S.DEFAULT_N_MC, clairvoyant: bool = True,
                oracle_rng: np.random.Generator | None = None, persistence_oracle: bool = False,
                persist_rng: np.random.Generator | None = None) -> Panel:
    """Simulate the path, fix the origins, compute the oracle and the requested bases.

    ``base_cfg`` maps base name -> its parameters (``const.mult``, ``lagged_rv.lookback_bars`` /
    ``quantile_mult``). The oracle Monte Carlo stream defaults to ``[seed, ORACLE_STREAM]``. With
    ``persistence_oracle`` the panel also carries the persistence oracle (``clairvoyant=False``: the current
    regime multiplier is frozen over the target window) in ``oracle_persist_log_upper``, stream
    ``[seed, PERSIST_ORACLE_STREAM]`` unless ``persist_rng`` is given; D6 is reported against both.
    """
    t0 = time.perf_counter()
    cfg = make_sim_config(spec.family, spec.seed, n_days, sim_cfg, regime_cfg)
    path = S.simulate_path(cfg)
    fe = fit_end_bar(path, fit_days)
    origins = panel_origins(cfg.n_bars, spec.horizon, spec.stride, fe)
    if origins.size == 0:
        raise ValueError("no origins: the path is too short for the fit period plus the horizon")
    t1 = time.perf_counter()
    oracle = S.oracle_path(cfg, path, origins, spec.horizon, spec.level, rng=oracle_rng, n_mc=n_mc,
                           clairvoyant=clairvoyant)
    persist = None
    if persistence_oracle:
        prng = persist_rng if persist_rng is not None else np.random.default_rng([cfg.seed, PERSIST_ORACLE_STREAM])
        persist = S.oracle_path(cfg, path, origins, spec.horizon, spec.level, rng=prng, n_mc=n_mc, clairvoyant=False)
    t2 = time.perf_counter()
    eval_mask = origins >= fe + int(round(burnin_days * cfg.bars_per_day))
    panel = Panel(spec, cfg, path, origins, fe, eval_mask, path["regime"][origins].astype(str),
                  metric_events(path["events"]), oracle, oracle_persist_log_upper=persist)
    bc = dict(base_cfg or {})
    for name in bases:
        panel.bases[name] = base_log_upper(name, panel, bc.get(name))
    panel.seconds = {"simulate": t1 - t0, "oracle": t2 - t1, "bases": time.perf_counter() - t2}
    return panel


# ------------------------------------------------------------------------------------------- runs
@dataclass
class RunResult:
    fc: pd.DataFrame
    theta_final: float
    seconds: float


def run_calibrator(x, origins, base_log_upper, spec: CalibratorSpec, alpha: float, horizon: int, stride: int,
                   regime=None, oracle_log_upper=None, eval_mask=None, oracle_persist_log_upper=None) -> RunResult:
    """Run one calibrator configuration over the series and return its per-forecast table.

    Columns: those of ``evf.metrics.forecast_table`` plus ``partial`` (final partial sum), ``miss_known``,
    ``in_eval`` (inside the evaluation period) and, when given, ``oracle_log_upper`` and
    ``oracle_persist_log_upper`` (the persistence oracle, D6 robustness). Tail forecasts are closed by
    ``finalize()`` (``finalize_tail=True``).
    """
    x = np.asarray(x, dtype=float)
    origins = np.asarray(origins, dtype=int)
    b = np.asarray(base_log_upper, dtype=float)
    if b.shape != origins.shape:
        raise ValueError("base_log_upper must align with origins")
    K = pending_count(horizon, stride)
    t0 = time.perf_counter()
    cal = run_series(x, origins, b, finalize_tail=True, **spec.calibrator_kwargs(alpha, horizon, K))
    assert cal.n_pending == 0
    fc = forecast_table(cal, x, regime)
    F = cal.forecasts
    n = len(F)
    fc["partial"] = np.fromiter((f.partial for f in F), dtype=float, count=n)
    fc["miss_known"] = np.fromiter((f.miss_known for f in F), dtype=bool, count=n)
    if oracle_log_upper is not None:
        o = np.asarray(oracle_log_upper, dtype=float)
        if o.shape != origins.shape:
            raise ValueError("oracle_log_upper must align with origins")
        fc["oracle_log_upper"] = o
    if oracle_persist_log_upper is not None:
        op = np.asarray(oracle_persist_log_upper, dtype=float)
        if op.shape != origins.shape:
            raise ValueError("oracle_persist_log_upper must align with origins")
        fc["oracle_persist_log_upper"] = op
    fc["in_eval"] = np.ones(n, dtype=bool) if eval_mask is None else np.asarray(eval_mask, dtype=bool)
    return RunResult(fc, float(cal.theta), time.perf_counter() - t0)


def cell_keys(panel: Panel, base: str, spec: CalibratorSpec) -> dict:
    """The cell-key columns (panel x base x calibrator) attached to forecast and summary rows. ``family`` is
    the DGP entry name (``PanelSpec.dgp``; equal to the sim family for the standard entries) and
    ``regime_family`` the ``evf.sim`` family it is built on."""
    s = panel.spec
    d = {"family": s.dgp, "regime_family": s.family, "base": base, "horizon": int(s.horizon),
         "stride": int(s.stride), "K": int(s.K), "level": float(s.level), "alpha": float(s.alpha), "seed": int(s.seed)}
    d.update(spec.key())
    d["window"] = int(spec.window(s.K)) if spec.has_window else 0
    return d


# ---------------------------------------------------------------------------------- Lemma 1 gate
def lemma1_check(fc: pd.DataFrame, alpha: float, eta: float, K: int, theta_final: float | None = None,
                 theta0: float = 0.0, tol: float = 1e-9) -> dict:
    """Check Lemma 1 (i) and (ii) (docs/proofs/lemma1.md) on one run with B and C computed post hoc.

    B = max(|log Y_i - b_i| over fully observed non-void forecasts, log S_i - b_i over every forecast with a
    positive partial sum) so that (A1') holds by construction; C = max |c_i| (so (A2) holds). Uses every
    issued forecast in issue order: (i) at every issue event and at the end (``theta_final``); (ii) for the
    running mean of err over the non-void forecasts issued so far.
    Returns B, C, the theta bounds and extremes, the largest ratio deviation / bound in (ii), and flags.
    """
    f = fc.sort_values("idx" if "idx" in fc.columns else "issue_bar", kind="stable")
    void = f["void"].to_numpy(dtype=bool)
    b = f["base_log_upper"].to_numpy(dtype=float)
    y = f["y"].to_numpy(dtype=float)
    yk = f["y_known"].to_numpy(dtype=bool) if "y_known" in f.columns else ~np.isnan(y)
    full = ~void & yk & np.isfinite(y) & (y > 0)
    B = float(np.max(np.abs(np.log(y[full]) - b[full]))) if full.any() else 0.0
    if "partial" in f.columns:
        part = f["partial"].to_numpy(dtype=float)
        pos = np.isfinite(part) & (part > 0)
        if pos.any():
            B = max(B, float(np.max(np.log(part[pos]) - b[pos])))
    c = f["correction"].to_numpy(dtype=float)
    C = float(np.max(np.abs(c))) if c.size else 0.0
    am = max(alpha, 1.0 - alpha)
    lo = -(B + C) - (K + 1) * eta * alpha
    hi = (B + C) + (K + 1) * eta * (1.0 - alpha)
    th = f["theta"].to_numpy(dtype=float)
    if theta_final is not None:
        th = np.append(th, theta_final)
    th_min, th_max = (float(th.min()), float(th.max())) if th.size else (0.0, 0.0)
    i_ok = abs(theta0) <= B + C + tol and th_min >= lo - tol and th_max <= hi + tol
    err = f["err"].to_numpy(dtype=float)[~void]
    T = np.arange(1, err.shape[0] + 1, dtype=float)
    if err.size:
        dev = np.abs(np.cumsum(err) / T - alpha)
        bound = 2.0 * (B + C) / (eta * T) + 2.0 * (K + 1) * am / T
        ratio = float(np.max(dev / bound))
        ii_ok = bool(np.all(dev <= bound + tol))
    else:
        ratio, ii_ok = 0.0, True
    return {"B": B, "C": C, "theta_lo": lo, "theta_hi": hi, "theta_min": th_min, "theta_max": th_max,
            "lemma_i_ok": bool(i_ok), "lemma_ii_ok": ii_ok, "lemma_ii_max_ratio": ratio,
            "lemma_ok": bool(i_ok and ii_ok), "n_nonvoid": int(err.shape[0])}


# ------------------------------------------------------------------------------- script utilities
def deep_merge(base: Mapping, override: Mapping) -> dict:
    """Recursive dict merge: mappings merge key by key, anything else in ``override`` replaces ``base``."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_study_config(path, quick: bool = False) -> dict:
    """Read configs/sim_study.yaml; with ``quick`` the ``quick`` block is deep-merged over the rest.
    The ``quick`` block itself is removed from the result and ``cfg['quick_mode']`` records the choice."""
    import yaml

    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    q = cfg.pop("quick", {}) or {}
    if quick:
        cfg = deep_merge(cfg, q)
    cfg["quick_mode"] = bool(quick)
    cfg["config_path"] = str(path)
    return cfg


def regime_cfg_for(cfg: Mapping, dgp: str) -> dict:
    """RegimeSpec overrides for the DGP entry ``dgp``: ``regimes.common`` updated by ``regimes.<dgp>`` minus the
    entry keys ``family`` / ``sim`` (see ``dgp_family`` / ``sim_cfg_for``)."""
    reg = cfg.get("regimes", {}) or {}
    out = dict(reg.get("common", {}) or {})
    out.update(reg.get(dgp, {}) or {})
    for k in _DGP_ENTRY_KEYS:
        out.pop(k, None)
    return out


def dgp_family(cfg: Mapping, dgp: str) -> str:
    """The ``evf.sim`` regime family of DGP entry ``dgp`` (``regimes.<dgp>.family``, default: the entry name)."""
    reg = cfg.get("regimes", {}) or {}
    entry = reg.get(dgp, {}) or {}
    return str(entry.get("family", dgp))


def sim_cfg_for(cfg: Mapping, dgp: str) -> dict:
    """SimConfig fields for DGP entry ``dgp``: ``cfg['sim']`` updated by ``regimes.<dgp>.sim`` (e.g. the
    high-persistence GARCH variant)."""
    reg = cfg.get("regimes", {}) or {}
    entry = reg.get(dgp, {}) or {}
    out = dict(cfg.get("sim", {}) or {})
    out.update(entry.get("sim", {}) or {})
    return out


def in_subset(spec: CalibratorSpec, subset: Mapping | None) -> bool:
    """Whether ``spec`` lies in a grid subset (keys eta / window_offset / kappa / tau / deadband; a missing
    key does not restrict; factors that do not apply to the correction are ignored)."""
    if not subset:
        return True
    if "eta" in subset and spec.eta not in [float(e) for e in subset["eta"]]:
        return False
    if spec.has_window:
        if "window_offset" in subset and spec.window_offset not in [int(w) for w in subset["window_offset"]]:
            return False
        if "kappa" in subset and spec.kappa not in [float(k) for k in subset["kappa"]]:
            return False
    if spec.correction in TAU_CORRECTIONS:
        if "tau" in subset and spec.tau not in [float(t) for t in subset["tau"]]:
            return False
        if "deadband" in subset and spec.deadband not in list(subset["deadband"]):
            return False
    return True


def git_sha(root) -> tuple[str, bool]:
    """(HEAD sha, dirty flag) via subprocess; 'unavailable: ...' when git or the repo is missing."""
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=str(root), capture_output=True,
                                    text=True).stdout.strip())
        return sha, dirty
    except Exception as e:  # pragma: no cover - depends on the environment
        return f"unavailable: {e}", True


def make_run_dir(out, prefix: str, seed: int, quick: bool):
    """results/<run_id>/ with run_id = <prefix>_<UTC stamp>_seed<seed>[_quick]; never overwrites."""
    import datetime as dt
    from pathlib import Path

    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out) / f"{prefix}_{stamp}_seed{seed}{'_quick' if quick else ''}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def base_meta(root, run_dir, seed: int, cfg: Mapping, argv: Sequence[str]) -> dict:
    """The meta.json skeleton every script writes: run id, seed, config, git SHA, versions, command line."""
    import platform
    import sys

    sha, dirty = git_sha(root)
    return {"run_id": run_dir.name, "seed": int(seed), "config": _jsonable(cfg), "git_sha": sha, "git_dirty": dirty,
            "argv": list(argv), "command": " ".join([sys.executable] + list(argv)), "python": sys.version,
            "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(),
            "started_utc": run_dir.name.split("_")[-2] if "_seed" in run_dir.name else ""}


def write_meta(run_dir, meta: Mapping) -> None:
    import json
    from pathlib import Path

    run_dir = Path(run_dir)
    meta = dict(meta)
    meta["outputs"] = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file() and p.name != "meta.json")
    (run_dir / "meta.json").write_text(json.dumps(_jsonable(meta), indent=2, default=str))


def _jsonable(obj):
    """Recursively convert numpy scalars / arrays, tuples and dataclasses for json.dumps."""
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return _jsonable(asdict(obj))
    return obj
