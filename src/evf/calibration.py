"""Event-driven online calibrators for one-sided bounds on monotone cumulative targets.

Reference implementation of docs/method_spec.md. Correctness > speed: this processes one bar at a time.

Usage per bar k (in time order):
    cal.observe_bar(k, x_k)        # x_k = r_k**2 >= 0; updates partial sums, early misses, resolutions
    if k is an origin:
        u = cal.issue(k, base_log_upper)   # frozen calibrated bound for target over bars (k, k+H]

Missing bars: pass x = nan. A pending forecast whose miss is NOT yet confirmed becomes void (no credit,
excluded from metrics). A forecast whose miss was already confirmed before the gap resolves as a miss
(err = 1, y_known = False): Y >= partial sum > bound holds whatever the missing increments are, so the
outcome is certain. Never voiding a confirmed miss is what makes Lemma 1 hold for the `when_known`
integrator (docs/proofs/lemma1.md, R2; docs/decisions/ADR-003).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

INTEGRATORS = ("none", "delayed", "when_known")
CORRECTIONS = ("none", "resolved", "naive", "gated", "gated_resolved", "expected")
DEADBANDS = ("hard", "soft")


def pending_count(horizon: int, stride: int) -> int:
    """K = ceil(H/s) - 1: forecasts pending just before an issue at periodic origins (Lemma A)."""
    return -(-horizon // stride) - 1


def window_feasibility(window: int, alpha: float, tau: float, horizon: int, stride: int) -> dict:
    """Diagnostic D2: can the gated rule ever tighten in a calm window? (ADR-004)

    In calm the window holds P = min(K, W) pending and R = W - K resolved forecasts; tightening needs
    P/W < alpha - tau, i.e. W > K/(alpha - tau).
    """
    K = pending_count(horizon, stride)
    P = min(K, window)
    R = max(window - K, 0)
    feasible = (P / window) < (alpha - tau)
    min_window = (int(K / (alpha - tau)) + 1) if alpha > tau else None
    return {"K": K, "P_calm": P, "R_calm": R, "tighten_feasible": feasible, "min_window": min_window}


@dataclass
class Forecast:
    idx: int
    issue_bar: int
    end_bar: int
    base_log_upper: float
    theta: float
    correction: float
    upper: float
    partial: float = 0.0
    miss_known: bool = False
    detect_bar: Optional[int] = None
    resolved: bool = False
    err: Optional[int] = None
    void: bool = False
    tail: bool = False  # voided by finalize() because the series ended before resolution
    y_known: bool = True  # False when a bar is missing after the miss was confirmed (err=1 certain, Y unknown)
    credited: float = 0.0  # total integrator credit received (for invariant checks)


@dataclass
class EarlyFeedbackCalibrator:
    alpha: float
    horizon: int  # bars
    eta: float = 0.01
    integrator: str = "delayed"
    correction: str = "none"
    window: int = 48
    kappa: float = 1.0
    tau: float = 0.0
    cmax: float = 1.0
    theta0: float = 0.0
    p_hat: Optional[Callable[[Forecast, int], float]] = None
    use_early: bool = True   # False = mask early confirmations for crediting and window counts (negative control)
    deadband: str = "hard"   # "hard": dev = L - alpha once |L - alpha| > tau; "soft": dev = sign * (|L - alpha| - tau)

    theta: float = field(init=False)
    forecasts: list = field(init=False, default_factory=list)
    _pending: dict = field(init=False, default_factory=dict)
    _last_bar: int = field(init=False, default=-(10**18))

    def __post_init__(self):
        assert 0 < self.alpha < 1 and self.horizon >= 1
        assert self.integrator in INTEGRATORS, self.integrator
        assert self.correction in CORRECTIONS, self.correction
        assert self.deadband in DEADBANDS, self.deadband
        self.theta = self.theta0

    # ------------------------------------------------------------------ events
    def _credit(self, f: Forecast, amount: float) -> None:
        if self.integrator != "none":
            self.theta += amount
        f.credited += amount

    def observe_bar(self, k: int, x: float) -> None:
        """Observe squared return x of bar k. Bars must arrive in increasing order.

        Pass x = math.nan for a missing bar: every pending forecast covering k becomes void, unless its
        miss was already confirmed, in which case it resolves as a certain miss (see module docstring).
        """
        assert k > self._last_bar, "bars must be processed in time order"
        self._last_bar = k
        missing = isinstance(x, float) and math.isnan(x)
        if not missing:
            assert x >= 0.0, "increments must be non-negative (monotone target)"
        done = []
        for i, f in self._pending.items():
            if not (f.issue_bar < k <= f.end_bar):
                continue
            if missing:
                if f.miss_known:
                    # Certain miss: Y >= partial > upper regardless of the missing bars (ADR-003).
                    f.resolved = True
                    f.err = 1
                    f.y_known = False
                    if self.integrator == "delayed" or (self.integrator == "when_known" and not self.use_early):
                        self._credit(f, self.eta * (1.0 - self.alpha))
                else:
                    f.void = True  # outcome undeterminable: no credit, excluded from metrics
                    f.resolved = True
                done.append(i)
                continue
            f.partial += x
            if not f.miss_known and f.partial > f.upper:
                f.miss_known = True
                f.detect_bar = k
                if self.integrator == "when_known" and self.use_early:
                    self._credit(f, self.eta * (1.0 - self.alpha))
            if k == f.end_bar:
                f.resolved = True
                f.err = int(f.miss_known)
                # delayed: credit at resolution; when_known: covers at resolution, misses at detection
                # (or at resolution when early information is masked).
                credit_now = self.integrator == "delayed" or (
                    self.integrator == "when_known" and (not self.use_early or f.err == 0))
                if credit_now:
                    self._credit(f, self.eta * (f.err - self.alpha))
                done.append(i)
        for i in done:
            del self._pending[i]

    # ------------------------------------------------------------- correction
    def _known_miss(self, f: Forecast) -> bool:
        """A miss counts as known if resolved, or early-confirmed and early information is in use."""
        return f.miss_known and (f.resolved or self.use_early)

    def window_counts(self):
        recent = [f for f in self.forecasts[-self.window:] if not f.void]
        n = len(recent)
        known_miss = sum(self._known_miss(f) for f in recent)
        resolved = [f for f in recent if f.resolved]
        res_miss = sum(f.err for f in resolved)
        pending_unknown = [f for f in recent if not f.resolved and not self._known_miss(f)]
        return n, known_miss, len(resolved), res_miss, pending_unknown

    def current_correction(self, now_bar: int) -> float:
        if self.correction == "none":
            return 0.0
        n, m, r, rm, pend = self.window_counts()
        if n == 0:
            return 0.0
        a, tau = self.alpha, self.tau

        def widen(L):      # fires when L - a > tau
            return (L - a - tau) if self.deadband == "soft" else (L - a)

        def tighten(U):    # fires when a - U > tau
            return (U - a + tau) if self.deadband == "soft" else (U - a)

        if self.correction == "resolved":
            dev = (rm / r - a) if r > 0 else 0.0
        elif self.correction == "naive":
            dev = m / n - a
        elif self.correction == "gated":
            # Interval logic on eventual misses in [M, M+P] (ADR-004: tightening infeasible if K/W >= a - tau).
            lo, hi = m / n, (m + len(pend)) / n
            if lo > a + tau:
                dev = widen(lo)
            elif hi < a - tau:
                dev = tighten(hi)
            else:
                dev = 0.0
        elif self.correction == "gated_resolved":
            # gated-v2 (ADR-004 option 2): widen on known misses (early information), tighten on the
            # resolved-only rate, so tightening is feasible whenever `resolved` is.
            lo = m / n
            if lo > a + tau:
                dev = widen(lo)
            elif r > 0 and rm / r < a - tau:
                dev = tighten(rm / r)
            else:
                dev = 0.0
        elif self.correction == "expected":
            ph = self.p_hat or (lambda f, t: a)
            dev = (m + sum(ph(f, now_bar) for f in pend)) / n - a
        else:  # pragma: no cover
            raise ValueError(self.correction)
        return max(-self.cmax, min(self.cmax, self.kappa * dev))

    # ------------------------------------------------------------------ issue
    def issue(self, k: int, base_log_upper: float) -> float:
        """Issue a frozen bound at origin k (call after observe_bar(k, ...))."""
        # Event order required by Lemma A / (A5) in docs/proofs/lemma1.md: bar-k updates precede the issue.
        assert k == self._last_bar, "issue(k) must be called after observe_bar(k)"
        c = self.current_correction(k)
        log_u = base_log_upper + self.theta + c
        upper = math.exp(min(log_u, 700.0))
        f = Forecast(len(self.forecasts), k, k + self.horizon, base_log_upper, self.theta, c, upper)
        self.forecasts.append(f)
        self._pending[f.idx] = f
        return upper

    @property
    def n_pending(self) -> int:
        return len(self._pending)

    def finalize(self) -> int:
        """End of series: resolve every still-pending forecast. A forecast whose miss is already confirmed
        resolves as a certain miss (ADR-003, credited once); any other becomes a `tail` void with no credit.
        Returns the number of forecasts touched."""
        n = 0
        for i, f in list(self._pending.items()):
            if f.miss_known:
                f.resolved = True
                f.err = 1
                f.y_known = False
                if self.integrator == "delayed" or (self.integrator == "when_known" and not self.use_early):
                    self._credit(f, self.eta * (1.0 - self.alpha))
            else:
                f.void = True
                f.tail = True
                f.resolved = True
            del self._pending[i]
            n += 1
        return n


def run_series(x, origins, base_log_upper, finalize_tail: bool = False, **kw) -> EarlyFeedbackCalibrator:
    """Convenience driver: x[k] squared returns (k = 0..T-1); origins sorted bar indices;
    base_log_upper[j] the base bound for origins[j]. With finalize_tail=True, forecasts still pending at
    the end of the series are closed by finalize() (tail voids / certain misses)."""
    cal = EarlyFeedbackCalibrator(**kw)
    oi = 0
    for k in range(len(x)):
        cal.observe_bar(k, float(x[k]))
        while oi < len(origins) and origins[oi] == k:
            cal.issue(k, float(base_log_upper[oi]))
            oi += 1
    if finalize_tail:
        cal.finalize()
    return cal
