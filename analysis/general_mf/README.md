# Is the class-function ansatz the true mean-field minimum? (Dec 2026)

## What is being tested
- **The current ansatz:** `mft_fast` minimizes over single-link distributions p(g) ∝ exp(h Re χ_F/n_F + k χ_A/n_A). That is equivalent to taking ⟨U⟩ = t·1.
- **The general mean field:** minimize over every p(g) on the group:

  F[p] = d Σ p ln p − (d/2)(d−1)[β Re tr(M M M† M†)/n_F + γ Re tr(A A A† A†)/n_A],

  with M = Σ p D_F(g) and A = Σ p D_A(g).
- **Implementation:** `core/general_mf.py` does this with an analytic gradient. The matrices come from GAP (`gap/`) and are matched to `groups.json` through the characters. The class ansatz is a stationary point of F[p] with the same F (tested).

## Two independent checks
- **`points.py`:** multi-start minimization of F[p] at given (β, γ). Starts include random matrix sources and two-element mixtures. Reports ΔF = F_class − F_general.
- **`subphase.py` / `subphase_run.py`:** frozen subgroup phases, with links uniform on a subgroup H:

  F_H = −d ln|H| − (d/2)(d−1)[β k_F/n_F + γ k_A/n_A],

  where k counts the H-invariant directions. The ansatz only contains H = G and H = {1}, so this lists every subgroup that beats it, and where.

## Results
Every β_c1, every β_c2 (BI: 3.59(5); none for SU(3), SU(4)) and every ridge triple point in `analysis/triple_points` is a global minimum of F[p] (ΔF ≤ 1e−13), **except:**
- **A5 3^(0) and 3^(1):** both ridge triple points are wrong (ΔF ≈ 4–5), and so is Clement's (ΔF ≈ 5.8). The A4 subgroup phase takes over from β ≈ 4.3 at γ < −1.6: k_F = 1, k_A = 0, F = −4 ln 12 − 1.5β.
- **A5 5^(0):** the C-ridge triple point is wrong (ΔF ≈ 0.84); the kink one is fine.
- **C4_A5:** its fundamental in `groups.json` is not faithful (the kernel is the C4 centre). It is A5's 4-dim irrep pulled back, so every C4_A5 result equals A5's.

## Phases the ansatz misses
All of these lie at larger β and more negative γ than the table entries.
- **Z_N:** see `analysis/triple_points`.
- **SU(2):** mixture states from β ≈ 3.6.
- **S108:** Z3 subgroup phase. The line is β = 2 ln 36 = 7.167 for γ < −4.24.
- **S216:** Q8 phase, along β = 6.59 − 0.375γ.
- **S648, S1080:** mixtures from β ≈ 12–13.
- **SU(4):** subgroup phases set in at the β below.

  | Group (adjoint) | Onset β |
  |---|---|
  | 2_A7 | 19.7 |
  | G6 | 17.7 |
  | SL2_9_d_C2 5^(0) | 10.7 |
  | C4_6_S5 5^(3) | 8.6 |
  | C4_6_S5 6^(0) | 11.8 |
  | A5_d_C8 5^(1) | 8.8 |
  | A5_d_C8 6^(1) | 9.8 |
  | SL2_9_d_C2_d_C2 5^(2) | 11.8 |

  The other adjoints have no subgroup phase in range.
