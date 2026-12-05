# Triple points and first-order lines (Dec 2026)

Code: `core/phase_structure.py` (tests in `core/tests/test_phase_structure.py`).
Scripts: `run_su.py`, `run_zn.py`, `complex_ansatz.py`. Results are in `results/` and figures in `figures/`.

## Fake first-order lines
- **Old detector:** a threshold on jumps in h, k, t or u. It reports a "line" wherever the minimizer hops between symmetry copies of one vacuum, and wherever the solution changes steeply but continuously. Switching to a threshold on t⁴ and u⁴ (∂F/∂β, ∂F/∂γ) removes the copies, but still flags the steep crossover as a wedge.
- **Accepted points:** only those where two non-equivalent local minima coexist at both ends of the final bisection bracket (`Group.boundaries`). With that rule, every SU(N) configuration has exactly one first-order line.
- **The one exception was G6, a data bug.** In `groups.json` the Sp(4,3) fundamental had class 15 = +1.5, which should be −1.5. Classes 15 and 16 are a complex-conjugate pair. The typo broke ⟨χ_F,1⟩ = 0 and ⟨χ_F,χ_A⟩ = 0, and with them the exact ±1 center symmetry, so the solver hopped between near-copies of the ordered vacuum. The value is fixed, and `test_character_tables_are_orthogonal` now checks every group. β_c1(G6) is unchanged at 7.2373.

## What kind of triple point
- **SU(N) subgroups:** every T_p is where the continuous (branch II) ridge leaves the single first-order line. None is a point where three phases coexist.
- **Z₄, Z₆, Z₈: exact triple points.** The disordered, Z_{N/2}-ordered and fully ordered phases coexist there:

  | Group | (γ, β) |
  |---|---|
  | Z₄ | (0.459201, 0.461827) |
  | Z₆ | (0.730466, 0.460674) |
  | Z₈ | (0.918402, 0.462547) |

  On h = 0 the free energy doesn't depend on β, so γ is exactly β_c(Z_{N/2}).
- **Z₅, Z₇, Z₉:** extra first-order lines run upward at negative γ. They separate h>0 from h<0 under the real ansatz. The Z₅ and Z₇ ones lie where the real ansatz fails (see below).

## Ridge meets line: method
- Follow the ordered branch through the first-order line, out to its spinodal.
- Locate the ridge on that branch, using either the kink (max of −∂²_γ ln Var fF) or the C ridge (max of 4u³ ∂_γ u).
- Root-solve ridge(β) − line(β) = 0 in β. There is no extrapolation and no resolution threshold.
- Quote the kink–C difference as the definitional uncertainty.

## Clement's definition
Clement's definition (`Results_Analysis.ipynb`): T_p is the first β at which the second-largest C peak along γ lies more than 1% (relative) from the C maximum. That marks where the grid can first resolve the ridge from the jump spike, not where the ridge meets the line. It is biased high by 1–8 in β and depends on the grid.

| group_adj | adjoint | kink (γ, β) | C (γ, β) | Clement (γ, β) |
|---|---|---|---|---|
| 2_A7_0 | 15^{(0)} | (-5.402, 11.059) | (-6.344, 11.939) | (-9.90, 15.31) |
| A5_0 | 3^{(0)} | (-4.250, 6.940) | (-4.786, 7.437) | (-5.79, 8.43) |
| A5_1 | 3^{(1)} | (-4.250, 6.940) | (-4.786, 7.437) | (-5.79, 8.43) |
| A5_2 | 5^{(0)} | (-2.307, 5.007) | (-2.654, 5.322) | (-4.16, 6.78) |
| A5_d_C8_0 | 4^{(2)} | (-1.793, 5.897) | (-2.147, 6.219) | (-6.88, 10.72) |
| A5_d_C8_1 | 5^{(1)} | (-3.187, 7.286) | (-3.787, 7.841) | (-9.14, 12.94) |
| A5_d_C8_2 | 6^{(1)} | (-4.539, 8.635) | (-5.371, 9.416) | (-13.30, 17.11) |
| BI_0 | [3.0, 3.0, 0 | (0.462, 2.569) | (0.514, 2.535) | — |
| BO_0 | [3.0, 3.0, - | (-0.340, 2.780) | (-0.263, 2.727) | — |
| BT_0 | [3.0, 3.0, - | (-0.634, 2.674) | (-0.631, 2.672) | — |
| C4_6_S5_0 | 4^{(4)} | (-1.433, 5.533) | (-1.720, 5.789) | (-4.00, 7.91) |
| C4_6_S5_1 | 5^{(3)} | (-4.376, 8.473) | (-5.138, 9.189) | (-10.29, 14.12) |
| C4_6_S5_2 | 6^{(0)} | (-3.015, 7.106) | (-3.568, 7.615) | (-7.99, 11.75) |
| C4_A5_0 | 3^{(0)} | (-4.250, 6.940) | (-4.786, 7.437) | (-5.79, 8.43) |
| C4_A5_1 | 3^{(2)} | (-4.250, 6.940) | (-4.786, 7.437) | (-5.79, 8.43) |
| C4_A5_2 | 4^{(1)} | (0.918, 15.317) | — | — |
| C4_A5_3 | 5^{(0)} | (-2.307, 5.007) | (-2.654, 5.322) | (-4.16, 6.78) |
| G6_0 | 15^{(1)} | (-6.612, 13.825) | (-7.664, 14.810) | (-9.09, 16.19) |
| S1080_0 | [8.0, 1.6180 | (-2.963, 7.572) | (-3.390, 7.952) | — |
| S108_0 | [4.0, 4.0, 4 | (-3.320, 6.408) | (-3.827, 6.873) | — |
| S216_0 | [8.0, 8.0, 8 | (-3.698, 7.248) | (-4.245, 7.752) | — |
| S648_0 | [8.0, 8.0, 8 | (-2.834, 7.101) | (-3.307, 7.523) | — |
| SL2_9_d_C2_0 | 5^{(0)} | (-5.274, 10.111) | (-6.209, 10.998) | (-13.13, 17.94) |
| SL2_9_d_C2_1 | 10^{(0)} | (-3.258, 8.078) | (-3.838, 8.608) | (-5.70, 10.37) |
| SL2_9_d_C2_d_C2_0 | 5^{(2)} | (-5.976, 11.272) | (-6.946, 12.191) | (-10.69, 15.89) |
| SL2_9_d_C2_d_C2_1 | 10^{(3)} | (-3.759, 9.044) | (-4.462, 9.691) | (-5.78, 11.01) |

C4_A5 4^(1) has no physical ridge crossing; the kink entry there sits on the γ>0 branch and is spurious.

Z_N ridge-meets-line points (results/ZN_ridge_triple_points.json). Z2 and Z3 have none. All Z_N entries (β_c1, β_c2, exact and ridge triple points) are global minima of the general mean field with subgroup and two-element seeds:

| N | kink (γ, β) | C (γ, β) | Clement |
|---|---|---|---|
| 4 | (−0.302, 1.187) | (−0.297, 1.183) | (−0.38, 1.36) |
| 5 | (−0.132, 1.156) | (−0.109, 1.140) | (−0.23, 1.30) |
| 6 | (−0.035, 1.166) | (0.002, 1.142) | (0.0, 1.15) |
| 7 | (0.053, 1.163) | (0.101, 1.135) | (0.09, 1.22) |
| 8 | (0.136, 1.150) | (0.196, 1.115) | (0.18, 1.21) |
| 9 | (0.198, 1.136) | (0.288, 1.087) | (0.26, 1.18) |

For N ≥ 10 the kink follows a different root and the two definitions disagree badly.

## Caveat: the real ansatz is incomplete at negative γ
- **The ansatz:** `mft_fast` uses p(g) ∝ exp(h Re χ_F + k χ_A), which amounts to ⟨U⟩ = t·1 with t real.
- **Z_N test:** `complex_ansatz.py` allows complex H and K for Z_N. In the corner at large β and strongly negative γ the complex minimum is lower (`figures/ZN_complex_vs_real.png`):

  | Group | Max ΔF | Where (γ) |
  |---|---|---|
  | Z₄ | 0.15 | ≤ −0.8 |
  | Z₅ | 0.22 | ≤ −0.6 |
  | Z₆ | 0.32 | ≤ −0.5 |
  | Z₇ | 0.013 | −0.8 to −0.5 |
  | Z₈ | 0.055 | ≤ −0.3 |
  | Z₉ | ~0 | — |

  Negative γ suppresses ⟨U²⟩, so the true minimum spreads over two neighbouring elements, a state the real ansatz can't reach.
- **Unaffected:** results at γ ≈ 0, which includes β_c1, β_c2 and the Z_N ridge points.
- **Possibly affected:** the SU(4) triple points, which sit at γ ≈ −2 to −8 and large β. The full mean field there needs a matrix-valued source, p(g) ∝ exp(Re tr H†D_F(g) + …), which requires the representation matrices and not just class functions. This is not yet checked.
