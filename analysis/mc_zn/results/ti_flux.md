# Z8, S = -sum_p [b cos th + g cos 2th]: flux vs ice free energy (thermodynamic integration)

Code: `ti_flux.py` (runs), `ti_flux_analyze.py` (integration); raw data `raw_ti/{ice,flux,flux7}_L{4,8}.npz`;
full per-leg table `results/ti_flux_tables.md`; plot `results/ti_flux.png`. f = lnZ/V, 6 plaquettes/site
(d lnZ/db = 6V<P1>, d lnZ/dg = 6V<P2>).

Paths: ray (b,g) = lam(2,-1), dlam = 0.05 (hits (4,-2) at lam=2, (6,-3) at lam=3).
- ice: hot start at lam=0 (f = 4 ln 8 exact), up to lam=10 (L=8: 4) and back down.
- flux: uniform flux start at lam=10, reference f = 6 lam sqrt2 + (V+3)/V ln 8 (one plaquette config
  times gauge orbit x holonomies; lowest excitation costs ~2.5 lam = 25), down to 0 and back up.
- (7,-3): beta-leg 6 -> 7 -> 6 at g=-3 from each branch's (6,-3) configuration; flux cross-check
  from an independent frozen reference on the ray s(7,-3), s = 3 -> 1 (agrees to 5e-4).
Errors: blocked statistical errors propagated through the trapezoid sum, plus half the up/down
(hysteresis) difference. The 2^6 flux sign patterns add ln64/V (0.016 at L=4, 0.001 at L=8) to
f_flux, negligible.

| (b,g) | L | f_ice | f_flux | (F_flux - F_ice)/V |
|---|---|---|---|---|
| (6,-3) | 4 | 28.595 +- 0.019 | 27.565 | **+1.03 +- 0.02** |
| (6,-3) | 8 | 28.565 +- 0.050 | 27.542 | **+1.02 +- 0.05** |
| (7,-3) | 4 | 32.836 +- 0.019 | 31.804 | **+1.03 +- 0.02** |
| (7,-3) | 8 | 32.806 +- 0.050 | 31.781 | **+1.02 +- 0.05** |
| (4,-2) | 4,8 | 20.45 / 20.43 | no flux branch (melts at lam ~2.25-2.3) | n/a |

The ice wins at (6,-3) and (7,-3) by about 1.0 per site. For lam >~ 2.6 the integrands of the
two branches agree to 1e-4: both have P1 = 0.706, P2 = 0. So the whole difference is the ice's
residual entropy, s_ice = f - 6 e0 - ln 8 = 1.06 (L=4) / 1.03 (L=8) per site. The flux state has
s_flux ~ 0, which is (3/V) ln 8 plus fluctuations. For comparison, a Pauling estimate (2^{3V}
independent signs, 3V independent cube constraints, each satisfied with probability 20/64) gives 0.67.

Observations
- First-order transition on the ray at lam ~ 2.4-2.5: the fraction of |n_p|=1 plaquettes jumps
  from ~0.74 to ~0.96. It has hysteresis: at L=4 the up leg jumps at 2.45-2.5 and the down leg at
  2.35-2.4; at L=8, 2.55 and 2.35. All of the ice up/down difference comes from this region:
  0.037 per site at L=4 and 0.10 at L=8, which sets the ice error bar.
- (4,-2) (lam=2) is below the transition. There the state is a C-symmetric partially ordered phase
  (P1=0.64, |n|=1 fraction 0.67). The uniform-flux branch is not metastable there: it melts at
  lam = 2.30 (L=4) / 2.25 (L=8) and leaves residual trapped flux |<sin>| ~ 0.3 / 0.12 that is still
  decaying. So there is no flux free energy to quote at (4,-2).
- The hot-start ice at L=8 carries a small trapped net flux, max plane |<sin th>| ~ 0.08, that formed
  at lam < 2 and never decays. It is a frozen topological sector and costs nothing extensive in f.
- The earlier L=4 fixed-g=-3 hot run (beta P1 + g P2 = 4.00 < 4.24) was glassy because it came out
  of the n = +-2 phase. On the ray the ice reaches |n|=1 fraction 0.994 at lam=3 from both directions.
