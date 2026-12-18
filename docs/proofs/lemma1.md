# Lemma 1 — long-run coverage under credit accounting with a bounded correction

- Status: **proved with tightened constants; independently checked** (Phase 0, 2026-10-21). The lemma in
  `docs/method_spec.md` is *true as originally stated*, but (a) its constants were loose, and (b) two
  assumptions the proof needs were missing or too weak in the statement: credits must arrive **no later
  than resolution** (R1), and a void forecast must receive **no credit at any event** — zero *net* credit
  is not enough (R2).
- Nature of the result: a deterministic statement about the event-driven calibrator in
  `src/evf/calibration.py`. No distributional assumption on returns, no independence, no stationarity.
- Verification record: three adversarial `math-checker` reviews (logic / counting / numerical) plus
  per-issue adjudication (workflow `wf_ff8fdadc-c74`, 20 agents). Outcome: the argument was correct; the
  statement needed (A1′)/(A4′) below; constants unchanged. Numerical lens: 18,960 adversarial and random
  runs, 0 violations of (i) or (ii); (i) is attained to within $2.5\times10^{-7}$ by an explicit
  construction (so the $(K+1)\eta\max(\alpha,1-\alpha)$ term is sharp); the largest observed ratio of
  actual deviation to bound (ii) was $0.73$. Reproduced in `tests/test_calibration.py`
  (`test_lemma1_bounds_hold_with_post_hoc_B`, `test_pending_count_bound_is_K_plus_1`,
  `test_telescoping_invariant_with_missing_bars`).

## 1. Setting and notation

Bars are indexed $k = 1, 2, \dots$ and processed consecutively. Forecast origins $t_1 < t_2 < \dots$ are a
subset of bars (in the main design $t_i = i\,s$ with stride $s$). The horizon is $H \ge 1$ bars.

Forecast $i$ is issued at bar $t_i$ (after the bar-$t_i$ observation has been processed) and targets
$$Y_i = \sum_{k = t_i + 1}^{t_i + H} x_k, \qquad x_k \ge 0 .$$
Its **partial sum** at bar $k$ is $S_i(k) = \sum_{j=t_i+1}^{k} x_j$, non-decreasing in $k$.

The base forecaster supplies a log upper bound $b_i$. The **score** of forecast $i$ is
$$s_i := \log Y_i - b_i .$$
The calibrator issues the frozen log bound $\ell_i = b_i + \theta_i + c_i$, $u_i = e^{\ell_i}$, where
$\theta_i$ is the integrator state and $c_i$ the correction at the moment of issue. The miss indicator is
$$\mathrm{err}_i = \mathbf 1\{Y_i > u_i\} = \mathbf 1\{s_i > \theta_i + c_i\}.$$
Because $S_i(\cdot)$ is monotone, $\mathrm{err}_i = 1$ is *known* at the first bar $k$ with $S_i(k) > u_i$
(possibly $k < t_i + H$); $\mathrm{err}_i = 0$ is known only at bar $t_i + H$.

**Missing bars and void forecasts.** If some bar in $(t_i, t_i + H]$ is missing, forecast $i$ is
**void** *unless* $S_i(k) > u_i$ at some observed bar $k$ before the first missing bar. In that case
$Y_i \ge S_i(k) > u_i$ whatever the missing increments are (they are $\ge 0$), so $\mathrm{err}_i = 1$ is
certain; the forecast **resolves as a miss at the first missing bar** and is not void ($Y_i$ itself is
unknown, flag `y_known = False`). Consequently *a void forecast is never detected as a miss*. Void
forecasts are excluded from every count below. $\mathcal N(e)$ denotes the set of forecasts issued at
or before event $e$ that are never voided, and $T(e) = |\mathcal N(e)|$. A forecast **resolves** at bar
$t_i + H$, or earlier at the first missing bar in its horizon.

**Events.** All state changes happen at discrete events in a total order: for each bar $k$, first the
updates of the pending forecasts (partial sums, early-miss detections, resolutions, voidings, credits),
then — if $k$ is an origin — the issue of the new forecast. $\theta$ changes **only** at credit events.
For an event $e$, $\theta_e$ denotes the state after $e$ and $\theta_{e^-}$ the state just before it.

**Correspondence with the implementation.** `src/evf/calibration.py` realises this event model when
driven as its docstring requires: `observe_bar(k, ·)` for every bar index $k$ consecutively (`nan` for a
missing bar) and `issue(k, ·)` only after `observe_bar(k, ·)` (enforced by `assert k == self._last_bar`
and by `run_series`). The implementation issues $u_i = \exp(\min(\ell_i, 700))$ as an overflow guard; the
clip can only lower $u_i$, so it changes no outcome provided $\log Y_i \le 700$ for every non-void $i$
(**(A0)**; under (A1′) it suffices that $b_i + B \le 700$). For squared log returns of float64 prices
$\log Y_i \le 21$, so (A0) is vacuous; we assume it throughout.

## 2. Assumptions

- **(A1′) Bounded scores.** For every forecast $i$ (void or not) and every observed bar $k$ in its
  horizon with no missing bar in $(t_i, k]$: $\log S_i(k) - b_i \le B$. For every fully observed forecast,
  $s_i = \log Y_i - b_i \ge -B$. (For fully observed forecasts the first clause follows from $s_i \le B$
  because $S_i(k) \le Y_i$; it is an extra assumption only for forecasts that hit a missing bar.)
- **(A2) Bounded correction.** $|c_i| \le C$ for every $i$.
- **(A3) Initial state.** $|\theta_0| \le B + C$. Also $\eta > 0$, $0 < \alpha < 1$.
- **(A4′) Credit accounting.** Every non-void forecast $i$ receives **exactly one** credit
  $\eta(\mathrm{err}_i - \alpha)$ to $\theta$, at an event that is **no earlier** than the event at which
  $\mathrm{err}_i$ becomes known and **no later** than its resolution event. **A void forecast receives
  no credit at any event.** (`delayed` credits at resolution; `when_known` credits misses at detection and
  covers at resolution. With the void rule of §1 both satisfy (A4′): a detected forecast is never voided,
  and an undetected forecast that hits a gap was never credited. See R2 for why the scaffold's original
  void rule broke this.)
- **(A5) Pending bound.** At every event, the number of issued-but-unresolved forecasts is at most
  $K + 1$. For periodic origins with stride $s$ this holds with $K = \lceil H/s \rceil - 1$ (Lemma A).
  In particular $K = 0$ when $H = s$ and $K = 5$ when $H = 72$, $s = 12$.

## 3. Statement

**Lemma 1 (tight form).** Under (A1′)–(A5), for every event $e$:

**(i) Integrator confinement.**
$$-(B + C) - (K+1)\,\eta\,\alpha \;\le\; \theta_e \;\le\; (B + C) + (K+1)\,\eta\,(1-\alpha).$$

**(ii) Long-run coverage.** Let $T = T(e) \ge 1$ and let $\mathrm{err}_1, \dots, \mathrm{err}_T$ be the
eventual outcomes of the forecasts in $\mathcal N(e)$. Then
$$\Bigl|\frac1T \sum_{i=1}^{T} \mathrm{err}_i - \alpha\Bigr|
\;\le\; \frac{2(B + C)}{\eta\, T} \;+\; \frac{2(K+1)\,\max(\alpha, 1-\alpha)}{T}.$$

**Comparison with the spec's sketch.** It claimed $\theta \in [-(B+C) - (K+1)\eta,\, (B+C) + (K+1)\eta]$
and $|\bar{\mathrm{err}}_T - \alpha| \le \bigl(2(B+C) + 2(K+1)\eta\bigr)/(\eta T) + K/T
= 2(B+C)/(\eta T) + (3K+2)/T$. Since $(K+1)\eta\max(\alpha,1-\alpha) \le (K+1)\eta$ and
$2(K+1)\max(\alpha,1-\alpha) \le 2K+2 \le 3K+2$, both follow from (i)–(ii). (Its "$K/T$" counted the
uncredited forecasts just before an issue; at an issue event the count is $K+1$, which is what (ii) uses.)

## 4. Proof

### Lemma A (pending count for periodic origins)
Let origins be $t_i = i s$ and horizon $H$. By the event order of §1 the bar-$k$ updates precede the
issue at $k$, so the forecast with $t_i = k - H$ has resolved before the issue at $k$. Forecast $i$ is
unresolved during the processing of bar $k$ iff $t_i < k \le t_i + H$, i.e. $t_i \in [k-H,\, k-1]$. An
interval of $H$ consecutive integers contains at most $\lceil H/s \rceil$ multiples of $s$, so at most
$\lceil H/s\rceil = K+1$ forecasts are unresolved during bar updates. At the issue event of bar
$k \in s\mathbb Z$ the forecasts still unresolved are those with $t_i \in (k-H,\, k-1]$, i.e. $t_i = js$
with $k/s - H/s < j < k/s$: there are $\lceil H/s \rceil - 1 = K$ of them, plus the newly issued one,
$K+1$ in total. Missing bars only resolve forecasts earlier, so they cannot increase the count. $\square$

(For $H = 72, s = 12$: during bar $k = 73$ the unresolved origins are $\{12, 24, 36, 48, 60, 72\}$;
just before the issue at $k = 72$ they are $\{12, 24, 36, 48, 60\}$, i.e. $K = 5$ pending. If a caller
issued at $k$ *before* processing bar $k$ and $s \mid H$, the count would be $K+2$ and every constant
below would hold with $K$ replaced by $K+1$; the implementation forbids that order.)

### Two sign facts
Let $i$ be issued at an event where the integrator state is $\theta_i$.
- **(S+)** If $\theta_i > B + C$ then $\theta_i + c_i > B$ by (A2), so by (A1′) every observed partial
  sum satisfies $\log S_i(k) - b_i \le B < \theta_i + c_i$: forecast $i$ is never detected. Hence it is
  either fully observed with $\mathrm{err}_i = 0$ (credit $-\eta\alpha < 0$) or void (no credit). Either
  way its total credit is $\le 0$.
- **(S−)** If $\theta_i < -(B + C)$ then $\theta_i + c_i < -B$. If $i$ is fully observed, $s_i \ge -B >
  \theta_i + c_i$, so $\mathrm{err}_i = 1$ (credit $\eta(1-\alpha) > 0$); if it hits a missing bar it is
  either a confirmed miss (credit $\eta(1-\alpha)$) or void (no credit). Either way its total credit is
  $\ge 0$.

### Proof of (i), upper bound
Suppose, for contradiction, that $\theta_e > (B+C) + (K+1)\eta(1-\alpha)$ at some event $e$. Since
$(K+1)\eta(1-\alpha) > 0$, this gives $\theta_e > B + C \ge \theta_0$ by (A3), so $\theta_e \ne \theta_0$.
Credits are the only changes of $\theta$, hence at least one credit event $\le e$ exists, and the first
such event has pre-state $\theta_0 \le B + C$. Therefore the set
$\mathcal U = \{\text{credit events } \tau \le e : \theta_{\tau^-} \le B + C\}$ is non-empty. Let
$\tau = \max \mathcal U$.

*Claim 1: $\theta > B + C$ at every event in $[\tau, e]$ after $\tau$'s credit.* Suppose some credit
event $\tau' \in [\tau, e]$ had $\theta_{\tau'} \le B + C$, and consider the next credit event $\tau''$
after $\tau'$. Either $\tau''$ exists with $\tau'' \le e$: since $\theta$ is constant between consecutive
credit events, its pre-state is $\theta_{\tau''^-} = \theta_{\tau'} \le B + C$, so $\tau'' \in \mathcal U$
and $\tau'' > \tau$, contradicting the maximality of $\tau$. Or no credit event lies in $(\tau', e]$, so
$\theta_e = \theta_{\tau'} \le B + C$, contradicting the hypothesis. Constancy between credit events
extends the conclusion to every event. $\checkmark$

*Claim 2: $\theta_\tau \le B + C + \eta(1-\alpha)$.* The credit at $\tau$ is at most $\eta(1-\alpha)$ and
$\theta_{\tau^-} \le B + C$. $\checkmark$

*Claim 3: every positive credit at an event in $(\tau, e]$ belongs to a forecast issued before $\tau$,
and there are at most $K$ such forecasts.* By Claim 1 and (S+), a forecast issued at any event in
$(\tau, e]$ has total credit $\le 0$. A forecast issued before $\tau$ and credited in $(\tau, e]$ is
non-void (void forecasts are never credited, (A4′)) and uncredited at $\tau$, hence — by the "no later
than resolution" clause of (A4′) — unresolved just before $\tau$'s credit. Just before that credit, at
most $K+1$ forecasts are unresolved (A5), and one of them is the forecast credited at $\tau$ itself (a
credit happens no later than resolution, so the credited forecast is unresolved just before its credit
event; this holds for `delayed`, where credit and resolution are the same event, and for `when_known`,
where the detection credit precedes resolution). Hence at most $K$ forecasts issued before $\tau$ remain
uncredited after $\tau$, and each contributes at most $\eta(1-\alpha)$. $\checkmark$

Combining Claims 2–3,
$\theta_e \le \theta_\tau + K\eta(1-\alpha) \le (B+C) + (K+1)\eta(1-\alpha)$,
contradicting the hypothesis. Hence the upper bound in (i) holds at every event.

### Proof of (i), lower bound
Symmetric, using (S−). Suppose $\theta_e < -(B+C) - (K+1)\eta\alpha$; then $\theta_e < -(B+C) \le
\theta_0$ forces a credit event $\le e$, and the first one has pre-state $\theta_0 \ge -(B+C)$. Let
$\tau$ be the last credit event with $\theta_{\tau^-} \ge -(B+C)$; then $\theta_\tau \ge -(B+C) -
\eta\alpha$; afterwards every forecast issued while $\theta < -(B+C)$ has total credit $\ge 0$ by (S−);
at most $K$ earlier forecasts can still contribute $-\eta\alpha$ each. Hence
$\theta_e \ge -(B+C) - (K+1)\eta\alpha$. $\square$

### Proof of (ii)
Fix an event $e$ and write $\mathcal N = \mathcal N(e)$, $T = |\mathcal N|$. Split $\mathcal N$ into the
forecasts credited by $e$ ($\mathcal N_{\mathrm c}$) and those not yet credited ($\mathcal N_{\mathrm u}$).

*Telescoping.* By (A4′), every credit applied up to $e$ comes from a distinct forecast in
$\mathcal N_{\mathrm c}$ (forecasts that are ever voided carry no credit at any event), so
$$\theta_e - \theta_0 = \eta \sum_{i \in \mathcal N_{\mathrm c}} (\mathrm{err}_i - \alpha).$$

*Uncredited forecasts.* A forecast in $\mathcal N_{\mathrm u}$ is unresolved at $e$ (credits arrive no
later than resolution), so $|\mathcal N_{\mathrm u}| \le K+1$ by (A5). Each term
$\mathrm{err}_i - \alpha \in [-\alpha, 1-\alpha]$ has absolute value at most $\max(\alpha, 1-\alpha)$.

Therefore
$$\Bigl|\sum_{i \in \mathcal N} (\mathrm{err}_i - \alpha)\Bigr|
\le \frac{|\theta_e - \theta_0|}{\eta} + (K+1)\max(\alpha, 1-\alpha).$$

*Bounding $|\theta_e - \theta_0|$.* By (i) and (A3):
$\theta_e - \theta_0 \le (B+C) + (K+1)\eta(1-\alpha) + (B+C)$ and
$\theta_0 - \theta_e \le (B+C) + (B+C) + (K+1)\eta\alpha$, so
$|\theta_e - \theta_0| \le 2(B+C) + (K+1)\eta\max(\alpha, 1-\alpha)$.

Dividing by $T$:
$$\Bigl|\frac1T\sum_{i\in\mathcal N}\mathrm{err}_i - \alpha\Bigr|
\le \frac{2(B+C)}{\eta T} + \frac{(K+1)\max(\alpha,1-\alpha)}{T} + \frac{(K+1)\max(\alpha,1-\alpha)}{T},$$
which is (ii). $\blacksquare$

## 5. Remarks

- **R1 (credit latency).** The spec only required the credit to be applied "no earlier than
  $\mathrm{err}_i$ is known". Claim 3 and the uncredited-count step of (ii) use that a credit is applied
  **no later than resolution**. Without an upper bound on credit latency the lemma is false: postponing
  all credits indefinitely freezes $\theta$, and a constant score $s_i \equiv B > \theta_0 + C$ then
  misses forever. The implementation satisfies the clause (credit at detection or at resolution).
- **R2 (void forecasts — the subtle one).** The proof uses "no credit at any event for a void
  forecast" twice: in Claim 3 via (S+), and in the telescoping step. *Zero net credit* is not enough:
  if a forecast could be credited at detection and the credit reversed at voiding, then between those
  two events $\theta$ carries a transient $+\eta(1-\alpha)$ that nothing in (A1) controls (the original
  (A1) bounded only scores of non-void forecasts, and a to-be-voided forecast issued at $\theta > B+C$
  could still be detected). Explicit counterexample (verified): $H = s = 2$, $C = 0$,
  $\theta_0 = B - \epsilon$; forecast 1 misses with $s_1 = B$ (credit at resolution lifts $\theta$ above
  $B + C$); forecast 2 is issued there, its first bar is huge (detection, $+\eta(1-\alpha)$), its second
  bar is missing (void, credit reversed): at the detection event $\theta = B - \epsilon + 2\eta(1-\alpha)
  > (B+C) + (K+1)\eta(1-\alpha)$ with $K = 0$. The scaffold's original code was worse still — it never
  reversed the credit, so $\theta$ was unbounded under repeated gaps, breaking (i) and (ii). The fix
  adopted in `docs/decisions/ADR-003-void-semantics.md` is the void rule of §1: a confirmed miss is
  never voided (its outcome is certain), so a void forecast is never detected and never credited, and
  (A1′) extends the score bound to observed partial sums. Regression tests:
  `test_confirmed_miss_then_gap_resolves_as_miss_not_void`, `test_gap_before_confirmation_voids_without_credit`,
  `test_telescoping_invariant_with_missing_bars`.
- **R3 (what the bound is worth numerically).** $2(B+C)/(\eta T)$ is the usual ACI / quantile-tracking
  rate. With log-scale scores of range $B + C \approx 5$, $\eta = 0.01$ and $T = 8{,}760$ hourly origins
  (one year), the first term is $\approx 0.11$ — i.e. the guarantee only confines yearly coverage to
  $\alpha \pm 11$ percentage points. At $\eta = 0.05$ it is $\approx 0.023$. The lemma therefore rules out
  *permanent* miscalibration caused by early crediting or by the correction; it says nothing about
  conditional or transient coverage, which is exactly what H1–H3 must test empirically.
- **R4 (sharpness).** The leading term is the standard worst-case rate for integrator-type updates and
  cannot be improved in general (an adversary can hold the score at $\pm B$ for $\sim (B+C)/\eta$ steps).
  The $\theta$ bound (i) is attained: with a constant score $\sigma = B$, $\theta_0 = B - \epsilon$ and all
  $K+1$ pending forecasts missing, $\theta_{\max}/\text{bound} = 1 - 2.5\times 10^{-7}$ numerically for
  $K \in \{2, 5, 23\}$, both integrators. We do not claim the factor 2 on the pending term of (ii) is
  sharp (largest observed ratio $0.73$).
- **R5 (no role for the gate).** The proof uses only $|c| \le C$. Any correction rule — `resolved`,
  `naive`, `gated`, `expected` — inherits the guarantee as long as it is clipped to $[-C, C]$. The guarantee
  thus cannot distinguish a good correction from a bad one; H2/H3 do that.
- **R6 (alpha-space analogue).** In Gibbs–Candès alpha space the same argument goes through with
  $B + C$ replaced by $1$ (the level $\alpha_t$ saturates at $0$ and $1$ instead of the score range), and
  no bounded-score assumption is needed; the price is that the bound must be produced from $\alpha_t$ by
  an empirical quantile of past scores. See `docs/decisions/ADR-001-score-space.md`.

- **R7 (relation to prior delayed-feedback bounds; from the literature check).** The *delayed-feedback*
  content of Lemma 1 is not new. El Halabi & Brandt (arXiv:2609.07251, 2026) prove, for $\tau$-delayed
  ACI in alpha space, $|\bar{\mathrm{err}} - \alpha| \le \frac{1}{\gamma T}\sum_{\theta=1}^{\tau}
  \max\{\alpha_1^{(\theta)}, 1-\alpha_1^{(\theta)}\} + \tau/T$; Asch et al. (arXiv:2606.19642, 2026,
  Prop. S1) prove $(b + \tau\eta)/(\eta T)$ for $\tau$-delayed score-space quantile tracking under bounded
  $Y$; Wang & Hyndman (AcMCP, Cor. 1) prove $(b + \eta h)/(\eta(T-h))$; Hallberg Szabadváry (COPA 2024)
  gives the per-horizon version. With early feedback off ($K$ pending, no correction, $C = 0$,
  $\theta_0 = 0$) our (ii) reads $2B/(\eta T) + 2(K+1)\max(\alpha,1-\alpha)/T$, the same form as these
  up to constants (our $2B$ allows $\theta_0$ anywhere in $[-B, B]$ and a two-sided excursion). What
  Lemma 1 adds is only: (a) credits may arrive at *irregular* times between detection and resolution
  (early-confirmed misses), (b) an arbitrary bounded correction $c$ rides on top of $\theta$, and (c) the
  void rule. The paper must say exactly this and must show the $H = 1$h control reproduces the known
  bounds. See `docs/literature.md` §8.

## 6. Corollaries

**Corollary 1 (correction-only methods carry no guarantee).** With `integrator = none`, $\theta \equiv
\theta_0$ and $\ell_i = b_i + \theta_0 + c_i \le b_i + \theta_0 + C$. If $s_i \equiv B > \theta_0 + C$ then
every forecast misses, for any window, gain, or gate. Hence the spec's "corollary to check" is confirmed:
a bounded correction alone gives no long-run coverage.

**Corollary 2 (`when_known` is a bounded, non-negative lead of `delayed`).** Drive both integrators with
the *same* outcome sequence (i.e. ignore that their bounds, and hence outcomes, would differ). At any
event $e$,
$$\theta^{\mathrm{wk}}_e - \theta^{\mathrm{del}}_e = \eta(1-\alpha)\cdot
\#\{i : \text{miss known by } e,\ \text{not resolved by } e\} \in [0,\ (K+1)\eta(1-\alpha)].$$
At an **issue** event the just-issued forecast has $S_i(t_i) = 0 < u_i$ and so is not in this set, and by
(A5) at most $K$ other forecasts are unresolved; hence at every issue event — the only events at which a
bound is set — the lead is at most $K\eta(1-\alpha)$. Both constants are attained for $H = 72$, $s = 12$
(a single large increment at a non-origin bar gives $(K+1)\eta(1-\alpha)$ until the oldest pending
forecast resolves; the next issue sees exactly $K\eta(1-\alpha)$). So early crediting moves *issued
bounds* up by at most $K\eta(1-\alpha)$ in log scale relative to delayed crediting, and only transiently
(each term vanishes at resolution). For $K = 5$, $\eta = 0.05$, $\alpha = 0.1$ this is $0.225$ (bounds at
most $25\%$ wider); for $\eta = 0.01$, $0.045$. This quantifies the "naive early" over-widening of the
integrator; the correction's over-widening is a separate mechanism (`docs/phase0_review.md`, §3).

**Corollary 3 (negative control).** If $H = s$ then $K = 0$: no forecast is pending at any issue event,
every credit (early or at resolution) lands before the next issue, and the window counts satisfy
$P = 0$, $M = $ resolved misses, $N = R$. Hence `delayed` and `when_known` issue identical bounds, and
`resolved`, `naive` and `gated` (with $\tau = 0$) coincide (verified in 288 settings by the numerical
review and by `test_negative_control_no_pending_when_horizon_equals_stride`). With $\tau > 0$, `gated`
differs from `resolved` only through its dead-band, not through early information; see
`docs/phase0_review.md`, §2.
