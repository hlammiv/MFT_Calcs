# A5: full general-mean-field phase diagram (Dec 2026)

![A5 phase diagram](figures/A5_phase_diagram.png)

## Why A5 needs this
- For A5, the class-function ansatz (`mft_fast`) gets the phase diagram wrong at negative γ.
- Links spread over the A4 subgroup take over from β ≈ 4.29.
- Every ridge triple point quoted so far lies inside that A4 phase: kink, C, and Clement's.
- Here F[p] is minimized over all 60-element distributions p(g), using `core/general_mf.py`.

## Method
1. **Grid scan** (`scan.py`).
   - Grid: 56 × 73 points, β ∈ [0.25, 14], γ ∈ [−14, 4].
   - At each point F[p] is minimized from several kinds of start:
     - the class solution;
     - the uniform distribution;
     - a uniform state on one representative of every subgroup class (9 classes), at two strengths;
     - 12 random sources.
   - Each minimum is labelled by how many elements share the largest weight:
     - 60 = disordered;
     - 1 = ordered (the class state);
     - 12 = A4;
     - 3 = Z3.

   No other label occurs.
2. **Boundaries** (`refine.py`). For every pair of neighbouring grid points with different labels:
   - Each phase is followed toward the other by warm-started minimization.
   - Where both exist, the crossing of their free energies is found with brentq.
   - All 151 (3^(0)) and 217 (5^(0)) boundary segments are first order: the two minima coexist on both sides.
3. **Triple points** (`triple.py`): exact simultaneous solutions of the free-energy equalities.
4. **Ridge overlay** (`ridge.py`, `ridgecmp.py`):
   - The kink and C ridges of the class-ansatz ordered branch, from `core/phase_structure.py`.
   - Each is compared with the general-MF ordered boundary.

Run from this directory, in order: `scan.py`, `refine.py`, `triple.py`, `ridgecmp.py`, `plot.py`. Set `ADJ=0` or `ADJ=2` for each.
- `scan.py` takes about 10 min on 19 cores; the rest take seconds to minutes.
- `results/scan_*.pkl` is not committed.

## Results
Both adjoints give the same β_c1 = 2.7295 at γ = 0. Coordinates below are (β, γ).

### 3^(0) adjoint (3^(1) is its Galois image, so the diagram is identical)
| Boundary or point | Location |
|---|---|
| Disordered–ordered line | the class-ansatz line, β + γ ≈ 2.73 |
| Disordered–A4 line | β = 4.288332, exactly γ-independent |
| Ordered–A4 line | (4.50, −1.72) → (7.87, −4.25) → (13.54, −8.50) |
| Triple point, disordered/A4/ordered | (4.28833, −1.55943) |

- **Why the disordered–A4 line is flat:** the disordered state and the A4 state are both independent of γ. A4 has no invariant direction in the adjoint (k_A = 0).
- **Where it sits:** links leaking off A4 move the line below the frozen value 8/3 ln 5 = 4.29183.
- **No Coulomb-like region:** the class-ansatz kink and C ridges stay 0.6–0.9 inside the A4 phase (in γ) for every β ≤ 11.6. Beyond that they merge into the spinodal.

### 5^(0) adjoint
| Boundary or point | Location |
|---|---|
| Disordered–ordered line | as above |
| Disordered–A4 line | β = 4.288332 (the same line) |
| Triple point, disordered/A4/ordered | (4.28833, −1.56308) |
| Ordered–A4 line | up to the second triple point |
| Triple point, A4/Z3/ordered | (5.93929, −2.81564) |
| Ordered–Z3 line | (6.50, −3.17) → (13.84, −7.75) |
| A4–Z3 line | (6.29, −3.25) → (13.49, −12.25) |

The Z3 phase uses the 3-element subgroup, with k_F = 2 and k_A = 1.

**The ridge:**
- **C ridge:** stays 0.2–0.3 inside the A4 or Z3 phase for all β.
- **Kink ridge:** follows the ordered boundary within 0.02 in γ for 6.2 ≤ β ≤ 8.1.

Neither defines a triple point.

### Old triple points
All lie inside the A4 phase, as the open markers in the figure show.

| Adjoint | Definition | (β, γ) | ΔF = F_class − F_min |
|---|---|---|---|
| 3^(0) | kink | (6.940, −4.250) | 3.97 |
| 3^(0) | C | (7.437, −4.786) | 4.72 |
| 3^(0) | Clement | (8.43, −5.79) | 5.76 |
| 5^(0) | kink | (5.007, −2.307) | 1.07 |
| 5^(0) | C | (5.322, −2.654) | 1.54 |
| 5^(0) | Clement | (6.78, −4.16) | 2.67 |

For the paper, A5's triple points are the two exact ones in each table above, not ridge points.

C4_A5 in `groups.json` uses a non-faithful fundamental (kernel = centre C4). Its rows reproduce A5's 3^(0) and 5^(0) panels, so this diagram covers them too, until the intended embedding is known.

## Files
- `results/A5_adj{0,2}_boundaries.json`: boundary points by phase pair, and the triple points.
- `results/ridge_fine_*.json`: class-ansatz ridges.
- `results/edges_*.pkl`: raw refinement output.
- `figures/A5_phase_diagram.{png,pdf}`.
