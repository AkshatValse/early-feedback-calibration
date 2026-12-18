"""Simulation DGPs with a known oracle for the Phase 2 study (docs/research_plan.md Phase 2; phase_plan.md 2.1-2.2).

Model
-----
Five-minute squared log returns ``x_k`` for bars ``k = 0..T-1``:

    x_k        = sigma2_k * eps_k**2 + s_k
    sigma2_k   = m_k * h_k                                  (regime multiplier x GARCH component)
    h_{k+1}    = omega + a * h_k * eps_k**2 + b * h_k,       omega = sigma2_calm * (1 - a - b)
    eps_k      iid, standardised to unit variance: t_nu * sqrt((nu - 2) / nu), or N(0, 1)
    s_k >= 0   deterministic additive single-bar spikes (zero unless ``jump_mode == "additive"``)

``h`` is a GARCH(1,1) with unconditional mean ``sigma2_calm`` driven by the standardised innovations only,
so the regime multiplier ``m`` does not feed back into ``h`` (a multiplicative-component GARCH).  With
``garch_a = garch_b = 0`` the model is the iid DGP of ``scripts/phase0_gate_pilot.py`` (the pilot used raw
t5 draws with variance 5/3; here ``eps`` has unit variance so ``sigma2`` is the conditional variance).

The regime calendar (``m``, ``s``, the events table and the per-bar labels) is a function of the config and
``cfg.seed`` alone (stream ``[seed, SCHEDULE_STREAM]``); the innovations come from the Generator passed to
``simulate_path`` (default stream ``[seed, INNOVATION_STREAM]``).  Two paths with the same config therefore
share the burst/calm calendar even when their innovations differ.

Regime families (``RegimeSpec.family``), each a function ``(cfg, rng) -> RegimePath`` in ``REGIME_FAMILIES``:
  (a) ``none``        stationary GARCH(1,1), labels ``calm``, no events;
  (b) ``step_up``     bursts of ``burst_mult`` x calm variance lasting 1-3 days, separated by 35-55-day gaps;
  (c) ``step_down``   calm, a plateau at ``plateau_mult``, then a drop back to calm;
  (d) ``jumps``       isolated single-bar events (variance multiplier ``jump_mult`` -> event ``jump``, or an
                      additive increment ``jump_mult * sigma2_calm`` -> event ``spike``);
  (e) ``slow_drift``  log-linear ramp up over ``drift_days``, hold, log-linear ramp down;
  (f) ``heavy``       stationary GARCH(1,1) with t_{heavy_dof} (default t3) innovations, labels ``heavy``.

Per-bar labels (``REGIME_LABELS``): ``post_up`` / ``post_down`` / ``jump`` for ``post_window_bars`` bars from
the start of an up / down / jump-or-spike event (a later event overrides an earlier one), ``burst`` on
elevated bars outside those windows, ``drift`` on the ramps of (e), ``heavy`` for (f), ``calm`` otherwise.
Events table columns: ``type`` in ``EVENT_TYPES``, ``start_bar`` (first bar of the new regime), ``end_bar``
(last bar of that stretch, inclusive), ``mult``.

Oracle
------
Given the state at bar k -- ``h_k`` and ``eps_k**2`` (equivalently ``sigma2_k`` and ``r_k``) -- the conditional
law of ``Y_{k,H} = sum_{j=1}^{H} x_{k+j}`` is known.  The recursion, starting from the F_k-measurable
``h_{k+1} = omega + (a * eps_k**2 + b) * h_k``, is for j = 1..H

    eps_{k+j}   ~ iid standardised innovation
    x_{k+j}     = m_{k+j} * h_{k+j} * eps_{k+j}**2 + s_{k+j}
    h_{k+j+1}   = omega + (a * eps_{k+j}**2 + b) * h_{k+j}

``oracle_log_quantile`` / ``oracle_path`` estimate the (1 - alpha)-quantile of ``log Y_{k,H}`` by Monte Carlo
with ``n_mc`` paths and return the ``ceil((n_mc + 1)(1 - alpha))``-th order statistic (the conformal
quantile): given the state, the realised ``Y`` and the ``n_mc`` draws are exchangeable, so the bound covers
with probability exactly ``ceil((n_mc + 1)(1 - alpha)) / (n_mc + 1)`` -- ``1 - alpha`` up to ``1/(n_mc + 1)``
-- and the exceedance indicators of non-overlapping windows are uncorrelated.  The oracle knows the regime
calendar (it is part of the DGP), so it is clairvoyant about scheduled shifts inside the target window;
``clairvoyant=False`` gives the persistence oracle that freezes the current multiplier instead.

Misspecified bases (``base_const``, ``base_fitted_pre_shift``, ``base_lagged_rv``) return base log upper
bounds aligned to ``origins`` and use only bars with index <= the origin (anti-leakage tested).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FAMILIES = ("none", "step_up", "step_down", "jumps", "slow_drift", "heavy")
REGIME_LABELS = ("calm", "burst", "post_up", "post_down", "drift", "jump", "heavy")
EVENT_TYPES = ("up", "down", "jump", "spike")
EVENT_COLUMNS = ("type", "start_bar", "end_bar", "mult")
INNOVATION_DOF: dict[str, float | None] = {"t5": 5.0, "t3": 3.0, "normal": None}
JUMP_MODES = ("variance", "additive")
SCHEDULE_STREAM = 1     # np.random.default_rng([seed, SCHEDULE_STREAM]) draws the regime calendar
INNOVATION_STREAM = 2   # default innovation stream of simulate_path
ORACLE_STREAM = 3       # default Monte Carlo stream of oracle_path
DEFAULT_N_MC = 400
_LABEL_DTYPE = f"U{max(map(len, REGIME_LABELS))}"
_EVENT_LABEL = {"up": "post_up", "down": "post_down", "jump": "jump", "spike": "jump"}


# ------------------------------------------------------------------------------------------- configs
@dataclass(frozen=True)
class RegimeSpec:
    """Regime family and its parameters.  Durations are in days (converted with ``cfg.bars_per_day``)."""

    family: str = "none"
    # (b) step_up
    n_bursts: int | None = 4            # None: as many bursts as fit into n_days
    burst_mult: float = 4.0
    burst_days: tuple[float, float] = (1.0, 3.0)
    gap_days: tuple[float, float] = (35.0, 55.0)   # calm gap before each burst
    # (c) step_down
    plateau_start_days: float = 40.0
    plateau_days: float = 40.0
    plateau_mult: float = 4.0
    # (d) jumps
    n_jumps: int = 4
    jump_mult: float = 1000.0           # variance multiplier at the jump bar, or additive x = jump_mult * sigma2_calm
    jump_mode: str = "variance"         # "variance" -> event type 'jump'; "additive" -> event type 'spike'
    # (e) slow_drift
    drift_start_days: float = 30.0
    drift_days: float = 28.0            # length of each ramp
    drift_hold_days: float = 14.0
    drift_mult: float = 4.0
    # (f) heavy
    heavy_dof: float = 3.0
    # labelling: bars from the start of an up/down/jump event carry post_up/post_down/jump for this long
    post_window_bars: int = 864         # = 72 hourly origins x 12 bars, the protocol's L

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown regime family {self.family!r}; choose from {FAMILIES}")
        if self.jump_mode not in JUMP_MODES:
            raise ValueError(f"jump_mode must be one of {JUMP_MODES}")
        for name in ("burst_mult", "plateau_mult", "jump_mult", "drift_mult"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0")
        for name in ("burst_days", "gap_days"):
            lo, hi = getattr(self, name)
            if not (0 < lo <= hi):
                raise ValueError(f"{name} must satisfy 0 < lo <= hi")
        if self.n_bursts is not None and self.n_bursts < 0:
            raise ValueError("n_bursts must be >= 0 or None")
        if self.n_jumps < 1:
            raise ValueError("n_jumps must be >= 1")
        if not self.heavy_dof > 2:
            raise ValueError("heavy_dof must be > 2 (finite variance)")
        if self.post_window_bars < 1:
            raise ValueError("post_window_bars must be >= 1")


@dataclass(frozen=True)
class SimConfig:
    """Configuration of one simulated path (see the module docstring for the model)."""

    n_days: int
    seed: int = 0
    bars_per_day: int = 288
    innovation: str = "t5"              # 't5' | 't3' | 'normal'; family 'heavy' overrides with t_{heavy_dof}
    sigma2_calm: float = 1e-6           # unconditional variance of the GARCH component (per 5-minute bar)
    garch_a: float = 0.05               # ARCH coefficient; a = b = 0 gives iid squared returns
    garch_b: float = 0.93               # GARCH coefficient
    burnin_bars: int = 2000             # bars simulated and discarded so h_0 is drawn from the stationary law
    regime: RegimeSpec = field(default_factory=RegimeSpec)

    def __post_init__(self) -> None:
        if self.n_days < 1 or self.bars_per_day < 1:
            raise ValueError("n_days and bars_per_day must be >= 1")
        if self.innovation not in INNOVATION_DOF:
            raise ValueError(f"innovation must be one of {tuple(INNOVATION_DOF)}")
        if not self.sigma2_calm > 0:
            raise ValueError("sigma2_calm must be > 0")
        if self.garch_a < 0 or self.garch_b < 0 or self.garch_a + self.garch_b >= 1:
            raise ValueError("need garch_a, garch_b >= 0 and garch_a + garch_b < 1 (covariance stationarity)")
        if self.burnin_bars < 0:
            raise ValueError("burnin_bars must be >= 0")

    @property
    def n_bars(self) -> int:
        return self.n_days * self.bars_per_day

    @property
    def omega(self) -> float:
        """GARCH intercept such that E[h] = sigma2_calm."""
        return self.sigma2_calm * (1.0 - self.garch_a - self.garch_b)


def effective_dof(cfg: SimConfig) -> float | None:
    """Student-t degrees of freedom of the innovations (None = normal); family 'heavy' forces t_{heavy_dof}."""
    return cfg.regime.heavy_dof if cfg.regime.family == "heavy" else INNOVATION_DOF[cfg.innovation]


def draw_innovations(dof: float | None, size, rng: np.random.Generator) -> np.ndarray:
    """Standardised innovations: N(0, 1) if ``dof`` is None, else t_dof * sqrt((dof - 2) / dof) (unit variance)."""
    if dof is None:
        return rng.standard_normal(size)
    if not dof > 2:
        raise ValueError("t innovations need dof > 2 for a finite variance")
    return rng.standard_t(dof, size) * math.sqrt((dof - 2.0) / dof)


# ------------------------------------------------------------------------------------ regime schedule
@dataclass
class RegimePath:
    """Deterministic (given cfg.seed) regime calendar: multiplier, additive spikes, labels, events."""

    mult: np.ndarray        # m_k, len n_bars
    spike: np.ndarray       # s_k, len n_bars
    regime: np.ndarray      # str labels, len n_bars
    events: pd.DataFrame    # columns EVENT_COLUMNS, sorted by start_bar


def _bars(cfg: SimConfig, days: float) -> int:
    return round(days * cfg.bars_per_day)


def _require_days(cfg: SimConfig, needed: float, family: str) -> None:
    if cfg.n_days < needed:
        raise ValueError(f"regime {family!r} needs n_days >= {needed:g}, got {cfg.n_days}")


def _blank(cfg: SimConfig, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T = cfg.n_bars
    return np.ones(T), np.zeros(T), np.full(T, label, dtype=_LABEL_DTYPE)


def _events_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame({"type": pd.Series(dtype=object), "start_bar": pd.Series(dtype=int),
                             "end_bar": pd.Series(dtype=int), "mult": pd.Series(dtype=float)})
    df = pd.DataFrame(rows, columns=list(EVENT_COLUMNS))
    return df.sort_values("start_bar", kind="stable").reset_index(drop=True)


def _apply_event_windows(labels: np.ndarray, events: pd.DataFrame, window: int) -> None:
    """Label ``window`` bars from each event start (in start order, so a later event overrides an earlier one)."""
    for row in events.itertuples(index=False):
        s = int(row.start_bar)
        labels[s: s + window] = _EVENT_LABEL[row.type]


def regime_none(cfg: SimConfig, rng: np.random.Generator) -> RegimePath:
    """(a) stationary: m = 1, no events, every bar 'calm'."""
    mult, spike, labels = _blank(cfg, "calm")
    return RegimePath(mult, spike, labels, _events_frame([]))


def regime_heavy(cfg: SimConfig, rng: np.random.Generator) -> RegimePath:
    """(f) stationary with t_{heavy_dof} innovations (applied in simulate_path): m = 1, every bar 'heavy'."""
    mult, spike, labels = _blank(cfg, "heavy")
    return RegimePath(mult, spike, labels, _events_frame([]))


def regime_step_up(cfg: SimConfig, rng: np.random.Generator) -> RegimePath:
    """(b) calm gap ~ U(gap_days) then a burst ~ U(burst_days) at burst_mult, repeated n_bursts times."""
    spec, T = cfg.regime, cfg.n_bars
    mult, spike, labels = _blank(cfg, "calm")
    lo_g, hi_g = spec.gap_days
    lo_b, hi_b = spec.burst_days
    if spec.n_bursts is not None:
        _require_days(cfg, spec.n_bursts * (hi_g + hi_b) + 1, "step_up")
    rows: list[dict] = []
    pos, count = 0, 0
    while spec.n_bursts is None or count < spec.n_bursts:
        gap = _bars(cfg, float(rng.uniform(lo_g, hi_g)))
        burst = max(_bars(cfg, float(rng.uniform(lo_b, hi_b))), 1)
        start, end = pos + gap, pos + gap + burst - 1
        if end >= T - 1:                       # at least one calm bar must follow the burst
            if spec.n_bursts is not None:      # pragma: no cover - guarded by _require_days
                raise RuntimeError("step_up schedule did not fit; increase n_days")
            break
        mult[start: end + 1] = spec.burst_mult
        labels[start: end + 1] = "burst"
        rows.append({"type": "up", "start_bar": start, "end_bar": end, "mult": spec.burst_mult})
        rows.append({"type": "down", "start_bar": end + 1, "end_bar": T - 1, "mult": 1.0})
        pos, count = end + 1, count + 1
    for i in range(1, len(rows) - 1, 2):       # close each calm stretch at the next burst
        rows[i]["end_bar"] = rows[i + 1]["start_bar"] - 1
    events = _events_frame(rows)
    _apply_event_windows(labels, events, spec.post_window_bars)
    return RegimePath(mult, spike, labels, events)


def regime_step_down(cfg: SimConfig, rng: np.random.Generator) -> RegimePath:
    """(c) calm for plateau_start_days, plateau at plateau_mult for plateau_days, then calm (the drop)."""
    spec, T = cfg.regime, cfg.n_bars
    _require_days(cfg, spec.plateau_start_days + spec.plateau_days + 1, "step_down")
    mult, spike, labels = _blank(cfg, "calm")
    start = _bars(cfg, spec.plateau_start_days)
    end = start + max(_bars(cfg, spec.plateau_days), 1) - 1
    mult[start: end + 1] = spec.plateau_mult
    labels[start: end + 1] = "burst"
    events = _events_frame([{"type": "up", "start_bar": start, "end_bar": end, "mult": spec.plateau_mult},
                            {"type": "down", "start_bar": end + 1, "end_bar": T - 1, "mult": 1.0}])
    _apply_event_windows(labels, events, spec.post_window_bars)
    return RegimePath(mult, spike, labels, events)


def regime_jumps(cfg: SimConfig, rng: np.random.Generator) -> RegimePath:
    """(d) n_jumps isolated single-bar events, one per equal segment, placed uniformly in its middle half."""
    spec, T = cfg.regime, cfg.n_bars
    seg = T // spec.n_jumps
    if seg < 4:
        raise ValueError(f"regime 'jumps' needs n_bars >= 4 * n_jumps = {4 * spec.n_jumps}, got {T}")
    mult, spike, labels = _blank(cfg, "calm")
    rows: list[dict] = []
    for i in range(spec.n_jumps):
        bar = i * seg + int(rng.integers(seg // 4, seg - seg // 4))
        if spec.jump_mode == "variance":
            mult[bar] = spec.jump_mult
            kind = "jump"
        else:
            spike[bar] = spec.jump_mult * cfg.sigma2_calm
            kind = "spike"
        rows.append({"type": kind, "start_bar": bar, "end_bar": bar, "mult": spec.jump_mult})
    events = _events_frame(rows)
    _apply_event_windows(labels, events, spec.post_window_bars)
    return RegimePath(mult, spike, labels, events)


def regime_slow_drift(cfg: SimConfig, rng: np.random.Generator) -> RegimePath:
    """(e) log-linear ramp 1 -> drift_mult over drift_days, hold drift_hold_days, log-linear ramp back to 1."""
    spec, T = cfg.regime, cfg.n_bars
    _require_days(cfg, spec.drift_start_days + 2 * spec.drift_days + spec.drift_hold_days + 1, "slow_drift")
    mult, spike, labels = _blank(cfg, "calm")
    s0 = _bars(cfg, spec.drift_start_days)
    d = max(_bars(cfg, spec.drift_days), 1)
    hd = _bars(cfg, spec.drift_hold_days)
    ramp = math.log(spec.drift_mult) * np.arange(1, d + 1) / d       # equal log steps, ends at log(drift_mult)
    logm = np.zeros(T)
    logm[s0: s0 + d] = ramp
    logm[s0 + d: s0 + d + hd] = math.log(spec.drift_mult)
    logm[s0 + d + hd: s0 + 2 * d + hd] = math.log(spec.drift_mult) - ramp   # ends exactly at 0
    mult[:] = np.exp(logm)
    labels[s0: s0 + d] = "drift"
    labels[s0 + d: s0 + d + hd] = "burst"
    labels[s0 + d + hd: s0 + 2 * d + hd] = "drift"
    events = _events_frame([{"type": "up", "start_bar": s0, "end_bar": s0 + d - 1, "mult": spec.drift_mult},
                            {"type": "down", "start_bar": s0 + d + hd, "end_bar": s0 + 2 * d + hd - 1, "mult": 1.0}])
    return RegimePath(mult, spike, labels, events)   # ramps keep the 'drift' label: no post-event windows


REGIME_FAMILIES: dict[str, Callable[[SimConfig, np.random.Generator], RegimePath]] = {
    "none": regime_none, "step_up": regime_step_up, "step_down": regime_step_down,
    "jumps": regime_jumps, "slow_drift": regime_slow_drift, "heavy": regime_heavy,
}


def regime_schedule(cfg: SimConfig) -> RegimePath:
    """The regime calendar of ``cfg``: a pure function of the config (stream ``[cfg.seed, SCHEDULE_STREAM]``)."""
    return REGIME_FAMILIES[cfg.regime.family](cfg, np.random.default_rng([cfg.seed, SCHEDULE_STREAM]))


# -------------------------------------------------------------------------------------------- path
def garch_recursion(omega: float, a: float, b: float, h0: float, eps2: np.ndarray) -> np.ndarray:
    """h_k for k = 0..n-1 with h_0 = h0 and h_{k+1} = omega + (a * eps2_k + b) * h_k (sequential by nature)."""
    n = eps2.shape[0]
    out = np.empty(n)
    hk = float(h0)
    e = eps2.tolist()
    for k in range(n):
        out[k] = hk
        hk = omega + (a * e[k] + b) * hk
    return out


def garch_next(cfg: SimConfig, h: np.ndarray | float, eps2: np.ndarray | float):
    """h_{k+1} = omega + (a * eps_k**2 + b) * h_k: the F_k-measurable conditional variance component of bar k+1."""
    return cfg.omega + (cfg.garch_a * eps2 + cfg.garch_b) * h


def simulate_path(cfg: SimConfig, rng: np.random.Generator | None = None) -> dict:
    """Simulate one path.  ``rng`` drives the innovations only (default stream ``[cfg.seed, INNOVATION_STREAM]``);
    the regime calendar is ``regime_schedule(cfg)``.

    Returns a dict with arrays of length ``cfg.n_bars``: ``x`` (squared returns), ``sigma2`` (true conditional
    variance ``m * h``), ``h`` (GARCH component), ``eps2`` (standardised innovation squared), ``mult`` (m),
    ``spike`` (s), ``regime`` (str labels); plus ``events`` (DataFrame), ``dof``, ``innovation``, ``seed``, ``cfg``.
    """
    if rng is None:
        rng = np.random.default_rng([cfg.seed, INNOVATION_STREAM])
    sched = regime_schedule(cfg)
    dof = effective_dof(cfg)
    n_tot = cfg.n_bars + cfg.burnin_bars
    eps2 = draw_innovations(dof, n_tot, rng) ** 2
    h = garch_recursion(cfg.omega, cfg.garch_a, cfg.garch_b, cfg.sigma2_calm, eps2)
    h, eps2 = h[cfg.burnin_bars:], eps2[cfg.burnin_bars:]
    sigma2 = sched.mult * h
    x = sigma2 * eps2 + sched.spike
    return {"x": x, "sigma2": sigma2, "h": h, "eps2": eps2, "mult": sched.mult, "spike": sched.spike,
            "regime": sched.regime, "events": sched.events, "dof": dof,
            "innovation": "normal" if dof is None else f"t{dof:g}", "seed": cfg.seed, "cfg": cfg}


# ------------------------------------------------------------------------------------------ origins
def hourly_origins(n_bars: int, horizon: int, stride: int = 12, first: int | None = None) -> np.ndarray:
    """Origin bar indices ``first, first + stride, ...`` with ``k + horizon <= n_bars - 1`` (room for the target).
    ``first`` defaults to ``stride`` (the first full hour), as in the pilot."""
    if horizon < 1 or stride < 1:
        raise ValueError("horizon and stride must be >= 1")
    return np.arange(stride if first is None else first, n_bars - horizon, stride, dtype=int)


def _x_of(path: Mapping | np.ndarray) -> np.ndarray:
    return np.asarray(path["x"] if isinstance(path, Mapping) else path, dtype=float)


def _cumsum0(x: np.ndarray) -> np.ndarray:
    c = np.empty(x.shape[0] + 1)
    c[0] = 0.0
    np.cumsum(x, out=c[1:])
    return c


def realized_targets(x: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    """Y_{k,H} = sum_{j=1}^{H} x_{k+j} for each origin k (bars strictly after the origin)."""
    o = np.asarray(origins, dtype=int)
    if o.size and (o.min() < 0 or o.max() + horizon > x.shape[0] - 1):
        raise ValueError("every origin needs k + horizon <= n_bars - 1")
    c = _cumsum0(np.asarray(x, dtype=float))
    return c[o + horizon + 1] - c[o + 1]


# ------------------------------------------------------------------------------------------- oracle
@dataclass(frozen=True)
class DGPState:
    """DGP state at bar ``bar`` for the oracle: ``h`` = h_k, ``eps2`` = eps_k**2 (equivalently sigma2_k and r_k),
    the future multipliers m_{k+1..k+H} and spikes s_{k+1..k+H}, and the innovation dof (None = normal)."""

    bar: int
    h: float
    eps2: float
    mult_future: np.ndarray
    spike_future: np.ndarray
    dof: float | None


def dgp_state(path: Mapping, bar: int, horizon: int, clairvoyant: bool = True) -> DGPState:
    """Extract the oracle state at ``bar`` from a simulated path (``clairvoyant=False`` freezes m at m_bar, s = 0)."""
    T = path["x"].shape[0]
    if bar < 0 or bar + horizon > T - 1:
        raise ValueError("need 0 <= bar and bar + horizon <= n_bars - 1")
    if clairvoyant:
        mf, sf = path["mult"][bar + 1: bar + 1 + horizon].copy(), path["spike"][bar + 1: bar + 1 + horizon].copy()
    else:
        mf, sf = np.full(horizon, float(path["mult"][bar])), np.zeros(horizon)
    return DGPState(int(bar), float(path["h"][bar]), float(path["eps2"][bar]), mf, sf, path["dof"])


def conformal_rank(n_mc: int, level: float) -> int:
    """k = ceil((n_mc + 1) * level): the order statistic whose coverage is exactly k / (n_mc + 1)."""
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    k = math.ceil((n_mc + 1) * level)
    if k > n_mc:
        raise ValueError(f"n_mc = {n_mc} is too small for level {level}: need n_mc >= {math.ceil(level / (1 - level))}")
    return k


def _mc_targets(cfg: SimConfig, h_next: np.ndarray, mult_future: np.ndarray, spike_future: np.ndarray,
                rng: np.random.Generator, n_mc: int, dof: float | None) -> np.ndarray:
    """(n, n_mc) Monte Carlo draws of Y_{k,H} from the recursion in the module docstring."""
    n, H = mult_future.shape
    omega, a, b = cfg.omega, cfg.garch_a, cfg.garch_b
    h = np.repeat(np.asarray(h_next, dtype=float)[:, None], n_mc, axis=1)
    y = np.zeros((n, n_mc))
    for j in range(H):
        e2 = draw_innovations(dof, (n, n_mc), rng) ** 2
        y += mult_future[:, j: j + 1] * h * e2 + spike_future[:, j: j + 1]
        h = omega + (a * e2 + b) * h
    return y


def _log_quantile_rows(y: np.ndarray, level: float) -> np.ndarray:
    k = conformal_rank(y.shape[1], level)
    return np.log(np.partition(y, k - 1, axis=1)[:, k - 1])


def oracle_log_quantile(cfg: SimConfig, state: DGPState, horizon: int, level: float,
                        rng: np.random.Generator, n_mc: int = DEFAULT_N_MC) -> float:
    """Monte Carlo ``level``-quantile of log Y_{k,H} given ``state`` (see the module docstring for the recursion)."""
    if horizon < 1 or state.mult_future.shape[0] < horizon or state.spike_future.shape[0] < horizon:
        raise ValueError("state must carry at least `horizon` future multipliers and spikes")
    h_next = np.array([garch_next(cfg, state.h, state.eps2)])
    mf = np.asarray(state.mult_future[:horizon], dtype=float)[None, :]
    sf = np.asarray(state.spike_future[:horizon], dtype=float)[None, :]
    y = _mc_targets(cfg, h_next, mf, sf, rng, n_mc, state.dof)
    return float(_log_quantile_rows(y, level)[0])


def oracle_path(cfg: SimConfig, path: Mapping, origins: np.ndarray, horizon: int, level: float,
                rng: np.random.Generator | None = None, n_mc: int = DEFAULT_N_MC, clairvoyant: bool = True,
                chunk: int = 1024) -> np.ndarray:
    """Vectorised oracle: log ``level``-quantile of Y_{k,H} at each origin (the 'oracle base').

    Uses the state (h_k, eps_k**2) at each origin and the regime calendar for bars k+1..k+H only; realised
    bars after the origin are never read.  Origins are processed in chunks of ``chunk`` (memory n x n_mc).
    """
    if rng is None:
        rng = np.random.default_rng([cfg.seed, ORACLE_STREAM])
    o = np.asarray(origins, dtype=int)
    T = path["x"].shape[0]
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if o.size and (o.min() < 0 or o.max() + horizon > T - 1):
        raise ValueError("every origin needs k + horizon <= n_bars - 1")
    conformal_rank(n_mc, level)   # fail early
    dof = path["dof"]
    h_next_all = garch_next(cfg, path["h"][o], path["eps2"][o])
    out = np.empty(o.size)
    steps = np.arange(1, horizon + 1)
    for s in range(0, o.size, chunk):
        oo = o[s: s + chunk]
        if clairvoyant:
            idx = oo[:, None] + steps[None, :]
            mf, sf = path["mult"][idx], path["spike"][idx]
        else:
            mf, sf = np.repeat(path["mult"][oo][:, None], horizon, axis=1), np.zeros((oo.size, horizon))
        y = _mc_targets(cfg, h_next_all[s: s + chunk], mf, sf, rng, n_mc, dof)
        out[s: s + chunk] = _log_quantile_rows(y, level)
    return out


# ------------------------------------------------------------------------------- misspecified bases
def base_const(path: Mapping | np.ndarray, origins: np.ndarray, horizon: int, level: float,
               calm_sigma2: float, mult: float) -> np.ndarray:
    """Constant base log(mult * calm_sigma2 * horizon) at every origin (the pilot's base; ``level`` is ignored
    by design -- the constant is a multiple of the calm mean of Y, not a quantile)."""
    if not (calm_sigma2 > 0 and mult > 0):
        raise ValueError("calm_sigma2 and mult must be > 0")
    return np.full(np.asarray(origins).shape[0], math.log(mult * calm_sigma2 * horizon))


def base_fitted_pre_shift(path: Mapping | np.ndarray, origins: np.ndarray, horizon: int, level: float,
                          fit_end_bar: int) -> np.ndarray:
    """Empirical ``level``-quantile of log Y over every window (t, t+H] with t + H <= fit_end_bar, held fixed.
    All origins must be >= fit_end_bar so the fit never sees a bar after an origin."""
    x = _x_of(path)
    o = np.asarray(origins, dtype=int)
    if o.size and o.min() < fit_end_bar:
        raise ValueError("origins must be >= fit_end_bar (otherwise the fit would use bars after an origin)")
    if fit_end_bar > x.shape[0] - 1:
        raise ValueError("fit_end_bar must be a bar of the path")
    n_win = fit_end_bar - horizon + 1
    if n_win < 2:
        raise ValueError("fit period too short: need fit_end_bar >= horizon + 1")
    y = realized_targets(x, np.arange(n_win), horizon)
    q = float(np.quantile(np.log(y), level))
    return np.full(o.shape[0], q)


def base_lagged_rv(path: Mapping | np.ndarray, origins: np.ndarray, horizon: int, level: float,
                   lookback_bars: int, quantile_mult: float) -> np.ndarray:
    """HAR-like base log(quantile_mult * RV_lookback * H / lookback) with RV over the ``lookback_bars`` bars ending
    at the origin (bars t - lookback + 1 .. t; fewer if the series is shorter, scaled by the bars available).
    ``level`` is ignored by design (point forecast x multiplier)."""
    if lookback_bars < 1 or not quantile_mult > 0:
        raise ValueError("lookback_bars >= 1 and quantile_mult > 0 required")
    x = _x_of(path)
    o = np.asarray(origins, dtype=int)
    if o.size and (o.min() < 0 or o.max() > x.shape[0] - 1):
        raise ValueError("origins must be bars of the path")
    c = _cumsum0(x)
    lo = np.maximum(o + 1 - lookback_bars, 0)
    mean_x = (c[o + 1] - c[lo]) / (o + 1 - lo)
    return np.log(np.maximum(quantile_mult * mean_x * horizon, np.finfo(float).tiny))
