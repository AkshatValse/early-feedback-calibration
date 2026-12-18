# Method specification

## Setup
- Bars k = 1, 2, … (5-minute). Squared log return x_k = r_k^2 ≥ 0 observed at the close of bar k.
- Forecast origins every `stride` bars (hourly ⇒ stride = 12). Horizon H bars (1h = 12, 6h = 72, 24h = 288).
- Forecast i issued at origin t_i targets Y_i = Σ_{k=t_i+1}^{t_i+H} x_k.
- Base forecaster gives a log upper bound b_i for level 1−α. Calibrated bound u_i = exp(b_i + θ_i + c_i),
  where θ is an integrator (long-run calibration) and c a bounded fast correction. u_i is **frozen**.
- Partial sum S_i(k) = Σ_{j=t_i+1}^{k} x_j is non-decreasing in k. Miss err_i = 1{Y_i > u_i}.
  If S_i(k) > u_i for some k < t_i + H, err_i = 1 is known at k (**early confirmed miss**).
  err_i = 0 is only known at k = t_i + H.
- Missing bar inside a horizon: the forecast is **void** (no credit, excluded from metrics) unless its
  miss was already confirmed before the gap, in which case it resolves as a certain miss (ADR-003).
- Pending set at origin t: forecasts issued but not resolved. With horizon H and stride s, at most
  K = ⌈H/s⌉ − 1 forecasts are pending at an issue time (after processing bar t).
  ⇒ H = s (1h horizon, hourly origins): K = 0, early feedback cannot change any issued bound. Negative control.
  ⇒ H = 72, s = 12: K = 5.

## Integrator θ (credit accounting)
Each forecast contributes exactly one credit η(err_i − α) to θ in total.
- `delayed`: credit at resolution (standard delayed-feedback quantile tracking / ACI).
- `when_known`: miss credited at early confirmation, cover credited at resolution. Same total credit,
  different timing ⇒ asymmetric: widening arrives early, tightening late. This is the "naive early"
  integrator and the prime suspect for transient over-widening.

## Correction c (window of last W issued forecasts, non-void)
Let N = window size, M = known misses (resolved or early-confirmed), R = resolved, P = pending with
unknown outcome. Eventual misses ∈ [M, M+P].
- `resolved`: rate = (resolved misses)/R — rolling calibration without early info.
- `naive`: rate = M/N (pending treated as covered) — biased low.
- `gated` (ours): L = M/N, U = (M+P)/N.
  if L > α + τ: dev = L − α (certain excess ⇒ widen);
  elif U < α − τ: dev = U − α (certain deficit ⇒ tighten);
  else dev = 0 (ambiguous ⇒ hold).
- `expected`: rate = (M + Σ_pending p̂_i)/N with p̂_i an estimate of P(miss | S_i so far). Extension.
  With the default p̂_i = α this is exactly `naive` + αP/N (an offset in [0, αK/W]); and every
  pending-accounting rule issues bounds ≥ `naive` on a common window state at τ = 0 (ADR-004).
c = clip(κ·dev, −C, C). Note P/N shrinks as W grows: small W ⇒ fast but often ambiguous; sweep W.

## Lemma 1 (proved in Phase 0 — see `docs/proofs/lemma1.md` for the proof and the exact assumptions)
Assume (A1′) every observed partial sum satisfies log S_i(k) − b_i ≤ B and every fully observed
forecast has s_i = log Y_i − b_i ≥ −B; (A2) |c_i| ≤ C; (A3) |θ_0| ≤ B + C; (A4′) every non-void forecast
receives exactly one credit η(err_i − α), no earlier than err_i is known and **no later than its
resolution**, and a void forecast receives **no credit at any event**; (A5) at most K + 1 forecasts are
unresolved at any event (K = ⌈H/s⌉ − 1 for periodic origins). Then at every event

  −(B + C) − (K+1)ηα  ≤  θ  ≤  (B + C) + (K+1)η(1−α),

and for the T non-void forecasts issued so far

  | (1/T) Σ_{i≤T} err_i − α |  ≤  2(B + C) / (η T)  +  2(K+1)·max(α, 1−α) / T.

The earlier sketch's constants ((K+1)η and (2(B+C) + 2(K+1)η)/(ηT) + K/T) follow from these and were
loose; the θ bound is attained (sharp). Two assumptions were missing from the sketch: the credit-latency
upper bound, and "no credit at any event" for void forecasts (zero *net* credit is not enough — a
confirmed miss must therefore never be voided; ADR-003). Numerically the bound is weak at realistic
(η, T) (e.g. ≈ ±0.115 for B + C = 5, η = 0.01, T = 8,760, K = 5), so it rules out *permanent* miscalibration from
early crediting and from any bounded correction, nothing more: the TA's over-widening concern is about
**transient / conditional** behaviour and efficiency (width), which is what H2/H3 test. The alternative
alpha-space (Gibbs–Candès) form avoids the bounded-score assumption; ADR-001 chooses score space.

Corollaries (proved): correction-only methods (integrator = none) carry no such guarantee; on a common
outcome path `when_known` leads `delayed` by at most Kη(1−α) at issue events; at K = 0 all early and
delayed variants coincide (negative control; with τ > 0 `gated` differs from `resolved` only by its
dead-band).

Note on the ambiguous zone: `c` is recomputed from the window at every issue, so "hold" in the gated
rule means c = 0 at that issue (stateless), not "keep the previous c" (ADR-004).

## Open design questions (resolve via ADRs)
1. Score space vs alpha space. 2. Whether c decays toward 0 in the ambiguous zone or holds.
3. p̂ model for `expected` (e.g. conditional quantile of remaining variance from the base model).
4. Separate (θ, c) per level or a joint monotone constraint so the 95% bound ≥ 90% bound.
5. Pooled vs per-asset calibrator state.
