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
`verify_all.py` runs `general_mf.verify` on all 86 quoted points in `points/` (results in `results/verify_all.json`). `verify` relaxes starts seeded on every subgroup class (words exported by `gap/words.g`), not just random sources.

- **Holds (ΔF ≤ 1e−12):**
  - every β_c1;
  - every β_c2 (BI: 3.59(5); none for SU(3), SU(4));
  - every kink ridge triple point outside A5 / C4_A5.
- **Fails:**

  | Group, adjoint | Triple point | (β, γ) | ΔF | Winning state |
  |---|---|---|---|---|
  | A5, 3^(0) and 3^(1) | kink | (6.940, −4.250) | 3.97 | A4 |
  | | C | (7.437, −4.786) | 4.72 | A4 |
  | | Clement | (8.43, −5.79) | 5.76 | A4 |
  | A5, 5^(0) | kink | (5.007, −2.307) | 1.07 | A4 |
  | | C | (5.322, −2.654) | 1.54 | A4 |
  | | Clement | (6.78, −4.16) | 2.67 | A4 |
  | C4_6_S5, 5^(3) | C | (9.189, −5.138) | 1.20 | Z3 |
  | SL2_9_d_C2, 5^(0) | C | (10.998, −6.209) | 0.94 | Z3 |
  | SL2_9_d_C2_d_C2, 5^(2) | C | (12.191, −6.946) | 0.77 | Z3 |
  | A5_d_C8, 5^(1) | C | (7.841, −3.787) | 0.13 | Z3 |

  - The kink triple points of the four non-A5 adjoints survive.
  - The full A5 diagram, which replaces A5's ridge triple points with exact ones, is in `a5/`.
- **C4_A5:** its fundamental in `groups.json` is not faithful (the kernel is the C4 centre). It is A5's 4-dim irrep pulled back, so every C4_A5 result equals A5's.
- **Correction (earlier, d59bd71):**
  - That commit's check used random sources only. It missed A5 5^(0) kink and the four Z3 cases above.
  - A frozen subgroup bound (`subphase.py`) is not enough either. For A5_d_C8 5^(1) C, the frozen Z3 state lies 1.32 above the class state, but the relaxed one lies 0.13 below.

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
