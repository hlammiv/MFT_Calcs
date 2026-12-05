# Odaka & Fukugita (NPB B220 (1983) 471): reconciliation report

I could not save this to (workflow scratch, not kept) REPORT.md because the harness blocks subagents from writing report files. The full report is below.

Four investigations were run. Each was checked by an independent skeptic with its own solver and its own digitizer. Every number comes from code that was run or from pixel measurements of the 300–600 dpi renders. "Ours" means our mft_fast mean field with W = -F/d, h = 2K, k = 2H. Two separately written solvers reproduce it to 4 digits.

**Bottom line:**
- Most of the apparent disagreement came from our side:
  - rough eyeballed read-offs of the figures;
  - a peak-finder bug in `odaka.py`;
  - a factor of 4 too large in our specific heat.
- With those fixed, we agree with the paper on:
  - branch I, to 1–2%;
  - the Fig. 4 topology, with lines within 0.02–0.08;
  - branch II for N = 8–12, to 3%.
- Several leftover differences come from the paper disagreeing with itself or with exact mean-field limits.
- Two things are still unexplained:
  - the ordered-phase μ in Figs. 1 and 2;
  - the lower first-order line at large β.

## 1. Summary table

| # | Discrepancy | Explanation | Status | Confidence (after skeptic) |
|---|---|---|---|---|
| 1 | Branch I (γ=0 first order) about 5% above the paper at small N | Came from eyeballed read-offs (Z4 0.87, Z2 0.39–0.45). Pixel-measured agreement is 1–2%. | resolved-by-us | high |
| 1b | Branch I shape: paper about 1–2% below ours at N=3–7, about 0.5–2% above at N≥9 | Small systematic shape difference. The skeptic says it is real, not noise. Cause unknown; possibly a coarse 1983 β grid. | unresolved (minor) | medium |
| 2 | Eqs. (8)/(13) as printed give a different bound | dF0/dK has to mean 2t in the −K dF0/dK term but t in the quartic term. Read literally, β_c drops 16x (about 0.076 at large N). The consistent bound is our −F/d. | paper typo / convention | high |
| 3 | Fig. 1 μ plateau is 0.49, our μ is 2 | Fig. 1 plots Var(cos θ) = μ_ours/4. | convention difference | high |
| 4 | Fig. 2 C/γ² peak: ours 9.36, paper about 2.1 | `odaka.py` uses 16u³u′. The paper's numbers correspond to 4u³u′ = ∂(u⁴)/∂γ, which peaks at 2.34. The paper's peak runs off-scale above 2.2. | resolved-by-us (prefactor) | high |
| 4b | Fig. 2 shape: ordered-side wing 40–70% of ours; peak at about −0.15 vs our −0.091 | With no shift, the Coulomb side (γ ≤ −0.2) matches within about 0–10%. The ordered side is the same problem as #5. | unresolved / paper suspected | medium |
| 5 | Fig. 1 ordered-phase μ is below ours and falls about 10% faster | At γ=0 (H=0, plain Wilson mean field) the paper's μ needs couplings about 1.12x larger. That would move Z6 branch I to about 1.02, which contradicts the paper's own Figs. 3 and 4. | paper error suspected (the skeptic's finding; the investigator had blamed "their numerics") | medium |
| 6 | Erratic branch II in our Fig. 3 (Z10 1.16, Z11 1.48, Z13 1.78) and a flat Z4 ridge at γ≈−0.25 | Bug in `heat_peak()`. The `20*median(|du|)` jump mask hides about 550 of 1601 points, including the true peak. The global argmax then picks spurious maxima next to first-order jumps. | resolved-by-us (bug) | high |
| 7 | Which definition of branch II (β_c2) the paper used | The "break" in log μ (maximum of −∂²lnμ/∂γ²) matches Fig. 3 within 3% for N=8–12 and eq. (14) within 1.3% at N=15–16. The specific-heat (C) ridge is better at N=7 but fails for N≥12. | mostly resolved; N=6–7 unresolved | medium |
| 8 | Eq. (14) (a=0.02, b=0.49) vs the paper's own Fig. 3 dots | Eq. (14) overshoots its own dots by up to 0.21 (N=11). The dots fit a≈0.018, b≈0.57. | paper looseness | high |
| 9 | Z6 branch II: we have no separate γ=0 crossing; γ_c2(Z6, β=1.4) | Our Z6 ridge runs into the first-order line at β≈1.147. The paper gives β_c2(Z6) as 1.25 (Fig. 3), 1.30 (Fig. 4b) and "≈1.3" (text), and puts γ_c2(β=1.4) at −0.044 (Fig. 4b), −0.098 (Fig. 1c arrow) and about −0.15 (Fig. 2). | paper inconsistency; our model differs | medium |
| 10 | Fig. 4 phase diagrams (Z4, Z6, Z8) | Same topology. Lines agree within 0.02–0.075, and the offsets are systematic. | resolved-by-us (bugs); leftover offsets plausibly the paper's | medium |
| 11 | Z4 lower first-order line at γ=−0.8: ours 1.461 | The paper's value is 1.502, not 1.58. Restricting H≥0 gives 1.5076, an almost exact match. The same restriction closes part of the Z6 gap and none of the Z8 gap. | partly convention (H≥0?); unresolved for Z8 | medium–low |
| 12 | Lower first-order line at β=1.4 (Z6): ours γ=−0.978, paper about −0.69 to −0.74 | Not a spinodal: our ordered branch survives past −1.1, and the paper's first ordered point (−0.70) matches our μ. The free-energy difference is very flat there. | unresolved | low |
| 13 | Fig. 4 misses exact mean-field limits | At β=0 the line must sit at the Z_{N/2} value. As γ→∞ the vertical line must go to the Z2 value 0.459. Z4 at γ=0 must be exactly twice the β=0 value. The paper misses each by up to 0.044. | paper drafting error | medium–high |
| 14 | H=0 at γ=0 | Follows exactly from k = 2(d−1)γu³ for N≥4. For Z3 and Z2, H is redundant. | consistent | high |
| 15 | "Factor 2" between eqs. (15) and (14) | The large-N coefficient of eq. (15) is 0.8/(2π²) = 0.0405 = 2.03 × 0.02. | consistent | high |

## 2. Key numbers

### Branch I (items 1, 1b)
- **Ours** (two independent solvers, identical):
  - N=2..14: 0.4592, 0.7305, 0.9184, 1.0539, 1.1434, 1.1900, 1.2079, 1.2135, 1.2151, 1.2155, 1.2155, 1.2156, 1.2156.
  - U(1): 1.2156.
  - Maximizing over (h,k) jointly gives the same values, so H=0 here.
- **Paper Fig. 3, four independent digitizations:**

  | Digitization | Corrects scan tilt? | N=2 | N=4 | N=6 | N=10 | N=14 |
  |---|---|---|---|---|---|---|
  | branch-I agent | yes | 0.458 | 0.914 | 1.130 | 1.234 | 1.235 |
  | branch-I skeptic | yes | 0.453 | 0.911 | 1.129 | 1.234 | 1.237 |
  | paper-consistency skeptic | no | 0.455 | 0.908 | 1.122 | 1.225 | 1.225 |
  | branch-II agent | no | 0.455 | 0.908 | 1.122 | 1.221 | 1.216 |

  - Uncertainty is about ±0.005 per pixel, plus up to 0.01 depending on whether the tilt is corrected (about 2.5 px over the frame height).
- **Ratio paper/ours:**
  - 0.98–1.02 with tilt correction (mean 1.004, rms 1.3%).
  - About 0.98–1.01 without it.
- **Where the skeptic disagreed:**
  - The +1.5–2% at N≥9 should not be folded into "±0.01". With tilt correction the dots and the vertical line sit at 1.235–1.242, which is 4–5 px to the right of 1.2156. The offset is real but small.
  - The Z2 match is about 1% (ratio 0.987), not 0.3%.
- **Fig. 4 γ=0 crossings vs Fig. 3:** they disagree by up to about 0.02, so the paper is inconsistent with itself here.

  | | Fig. 4 crossing | Fig. 3 | Ours |
  |---|---|---|---|
  | Z4 | 0.930–0.932 | 0.911–0.914 | 0.9184 |
  | Z6 | 1.126–1.132 | 1.122–1.130 | 1.1434 |
  | Z8 | 1.216–1.219 | 1.197–1.207 | 1.2079 |

- **Convention variants ruled out**, β_c at (N=2, N=4, N=8, U(1)):
  - eq. (8) taken literally: 0.029, 0.057, 0.076, 0.076;
  - no ½ in front of β: 0.230, 0.459, 0.604, 0.608;
  - an extra ½: 0.918, 1.837, 2.416, 2.431.

### Fig. 1 μ and Fig. 2 specific heat, Z6 at β=1.4 (items 3, 4, 4b)
- **Fig. 1 disordered plateau:** the paper reads 0.486–0.497. Var(cos θ) is 0.5 and our μ is 2.0.
- **Fig. 2, C/γ²** (ours is 4u³ du/dγ with du/dγ from implicit differentiation):
  - Our peak is 2.340 at γ = −0.091. The skeptic got 2.3398 at −0.0910.

    | γ | −0.6 | −0.4 | −0.3 | −0.25 | −0.2 | 0 | 0.05 | 0.1 | 0.2 |
    |---|---|---|---|---|---|---|---|---|---|
    | Paper | 0.265 | 0.61 | 0.95–0.96 | 1.23–1.26 | 1.70–1.74 | 1.015–1.035 | 0.706 | 0.48 | 0.21 |
    | Ours | 0.238 | 0.559 | 0.947 | 1.256 | 1.653 | 1.710 | 1.174 | 0.755 | 0.295 |

  - The paper's peak sits between −0.165 and −0.135 and runs off the top of the plot (above 2.2).
- **Other formulas tried for C/γ²:**

  | Formula | Result |
  |---|---|
  | 4u³u′ | best: rms 0.27 |
  | 6u³u′ | rms 0.65 |
  | 16u³u′ (current `odaka.py`) | rms 2.7 |
  | 64u³u′ | rms 12.6 |
  | (1+u)³u′/4 | peak only 1.44 |
  | u′ with h held fixed | C(−0.3) = 0.553 vs the paper's 0.96 |

- **Where the skeptic disagreed:** Fig. 2 should not be called a γ-shifted copy of our curve rescaled by 0.79. It matches the Coulomb side with no shift; the ordered side is 0.61–0.77 of ours.

### Fig. 1 ordered phase (item 5)
- **μ(β=1.4, γ=0)** (Var(cos)): paper 4.9–5.0e-3, ours 8.74e-3.
  - Matching the paper needs h ≈ 9.15, i.e. an effective β of about 1.56.
- **μ(β=1.3, γ≈0):** paper 7.5–8.5e-3, ours 1.09–1.23e-2.
- **Large-γ slope of ln μ:** paper −10.0 to −10.1, ours −9.05 to −9.2. The exact asymptote is −9.
- **Coupling rescale:** scaling both couplings by 1.117 brings the β=1.4 ordered-side ratios to 1.02–1.08.
- **No second solution:** a 2-D scan of F finds no other stationary point that gives μ = 5e-3.
- **Why this is a contradiction:** at γ=0, H=0, so the same W fixes both branch I and μ(β, γ=0). A 12% coupling rescale therefore contradicts the paper's own branch I.
- **Where the skeptic disagreed:** the investigator said this came from the authors' numerics, not from an inconsistency in the paper. The skeptic refuted that: it is an internal inconsistency in the paper.

### Branch II on the Wilson axis (items 6, 7, 8)
- **Paper Fig. 3 dots, N=6..12** (four digitizations agree within 0.007):
  - 1.251–1.259, 1.452–1.462, 1.690–1.702, 1.992–2.005, 2.337–2.349, 2.697–2.712, 3.193–3.207.
  - There are no dots for N≥13.
- **Ours, log-μ break ("kink"):**
  - N=7..16: 1.344, 1.655, 1.990, 2.358, 2.769, 3.229, 3.742, 4.308, 4.927, 5.596.
  - The skeptic confirmed N=7, 8, 9, 10, 12 and 15.
  - Difference from the paper for N=7..12: −7.4%, −2.1%, −0.1%, +0.9%, +2.7%, +1.1%.
- **Ours, C ridge:**
  - N=6..16: 1.147 (runs into the first-order line), 1.435, 1.731, 2.030, 2.326, 2.614, 2.883, 3.111, 3.243, 2.258, 2.047.
  - Within 3% for N=7–11, 10% low at N=12, and it fails for N≥15 because the peak becomes broad.
- **Old buggy values:** Z10 1.16, Z11 1.48, Z13 1.78.
- **Fits to a N² + b:**

  | Data and N range | a | b |
  |---|---|---|
  | Kink, N=7–12 | 0.0197 | 0.385 |
  | Kink, N=8–14 | 0.0200 | 0.36 |
  | Kink, N=10–16 | 0.0208 | 0.25 |
  | Paper dots, N=6–12 | 0.0179 | 0.57 |
  | Paper dots, N=8–12 | 0.0186 | 0.49 |
  | Paper dots, a fixed at 0.02 | 0.02 | 0.39 |

  - Eq. (14) minus the paper's own dots ranges from −0.05 to +0.21.
- **Where the skeptic disagreed:**
  - The kink is not better at every N. At N=7 the C ridge (1.435) beats the kink (1.344) against the paper's 1.456.
  - "Reproduces a=0.02" depends on the fit range, and b never reaches 0.49.
  - The defensible claim: the kink matches the Fig. 3 dots for N=8–12 and matches eq. (14) asymptotically at N=15–16 (4.93 vs 4.99, 5.60 vs 5.61).

### Z6 branch II (item 9)
- **γ_c2 at each β:**

  | β | 1.2 | 1.3 | 1.4 | 1.6 | 1.8 | 1.95 |
  |---|---|---|---|---|---|---|
  | Paper Fig. 4b | +0.050 | +0.003 | −0.044 | −0.147 | −0.259 | −0.359 |
  | Our C ridge | −0.019 | −0.055 | −0.091 | −0.163 | −0.235 | −0.288 |
  | Our kink | −0.046 | −0.077 | −0.107 | −0.166 | −0.226 | −0.269 |

  - The paper's line is steeper than any of our definitions.
- **The paper's own values at β=1.4:** −0.044/−0.049 (Fig. 4b), −0.097/−0.098 (Fig. 1c arrow) and about −0.15 (Fig. 2). Ours (−0.091) agrees only with Fig. 1c.

### Fig. 4 line by line (items 10, 11, 13)
- **Calibration:** each panel deskewed, affine fit to the tick marks, residuals ≤ 0.004.
- **Z4 first-order line, β at each γ:**

  | γ | 0.4 | 0.2 | 0 | −0.2 | −0.4 | −0.6 | −0.8 |
  |---|---|---|---|---|---|---|---|
  | Ours | 0.52 | 0.72 | 0.918 | 1.103 | 1.257 | 1.372 | 1.461 |
  | Paper | 0.546 | 0.751 | 0.932 | 1.101 | 1.255 | 1.395 | 1.502 |
  | Ours with H≥0 | – | – | – | 1.1036 | 1.264 | 1.3963 | 1.5076 |

- **Z6 lower line, β at γ = −0.4 / −0.6 / −0.7:**
  - ours 1.303 / 1.345 / 1.362;
  - paper 1.332 / 1.380 / 1.398;
  - ours with H≥0: 1.3105 / 1.3598 / 1.381.
- **Z8 lower line at γ=−0.2:** ours 1.265, ours with H≥0 1.2665, paper 1.315–1.316. H≥0 does not help here.
- **Z4 branch II, γ at β = 1.4 / 1.6 / 1.8 / 1.95:**
  - paper: −0.350 to −0.353, −0.452 to −0.456, −0.576 to −0.580, −0.687;
  - ours (16u³u′ peak; only its position matters here): −0.411 to −0.425, −0.516, −0.622, −0.700.
  - Where the skeptic disagreed: at β=1.4 the result depends on the γ step size, so the gap to the paper there is 0.06–0.075.
- **Z8 branch II crossing of γ=0:** ours 1.731; paper 1.716 by the investigator's read, about 1.73 by the skeptic's.
- **Exact limits:**

  | Limit | Z4 | Z6 | Z8 |
  |---|---|---|---|
  | β=0 line, exact | 0.4592 | 0.7305 | 0.9184 |
  | β=0 line, paper | 0.477–0.481 | 0.704–0.706 | 0.960–0.962 |
  | γ→∞ vertical line, exact | 0.459 | 0.459 | 0.459 |
  | γ→∞ vertical line, paper | 0.418–0.425 | 0.502 | 0.454 |

  - The paper/exact ratios at β=0 are 1.045, 0.966 and 1.048, so no single rescaling explains them.
  - The Z4 γ=0 crossing must be exactly twice the β=0 value. The paper draws 0.930–0.932, but twice its own β=0 value is 0.958–0.960.

### Lower line at β=1.4, Z6 (item 12)
- Our jump is between γ = −0.980 and −0.975. The paper puts it at about −0.69 (Fig. 4b) and −0.74 (Fig. 1 arrow).
- The paper's first ordered point (γ=−0.70) has μ = 0.054; ours is 0.056.
- So the branches agree and only the free-energy crossing differs. We did not find the cause.

## 3. Code changes, ranked
None of these change the branch-I solver in `mft_fast.py`; it needs no change.

1. **Fix `heat_peak()` in `odaka.py`.**
   - Remove the `|du| > 20*median(|du|)` mask and the global argmax.
   - Track the local ridge in the ordered/Coulomb region (h>1, or t>0.3).
   - Use an absolute jump threshold (|du|>0.01 per step, with a few points of padding) and ignore maxima within about 0.04 of a first-order line.
   - Better: solve directly for the β where ∂_γQ(β,0)=0 with ∂²_γQ<0, on the Newton-continued branch (`wilson_axis.py`).
2. **Compute du/dγ analytically** by implicit differentiation, instead of `np.gradient` across branch switches:
   - Solve J [dh, dk]ᵀ = [0, 2(d−1)u³], with J = [[1−D_h s_FF, −D_h s_FA], [−D_k s_FA, 1−D_k s_AA]].
   - Then du = s_FA dh + s_AA dk.
   - This could become a `Group.derivs` method in a copy of `mft_fast.py`.
3. **Specific heat:** use C/γ² = 4u³ du/dγ, not 16u³ du/dγ.
4. **Fig. 1:** plot Var(cos θ) = (1+u)/2 − t² = μ_ours/4.
5. **Branch II definition:** use the log-μ break, argmax_γ(−∂²lnμ/∂γ²), as the main comparison with Fig. 3 and eq. (14). Report the C ridge alongside it, noting that the C ridge wins at N=7 and the kink at N≥8.
6. **Detecting first-order lines:**
   - Canonicalize solutions first: h→|h| for even N, and k→|k| at h=0 for Z4.
   - Bisect along both β and γ.
   - Drop "jumps" where both sides end up in the same state.
7. **Optionally** add an H≥0 variant of the lower first-order line to the Fig. 4 reproduction, since it reproduces the paper's Z4 line.
8. **Update reference values** in the comparison scripts to the pixel-measured values above. Note that tilt correction shifts Fig. 3 branch I by up to 0.01.

## 4. Statements in the paper that appear to be wrong
Each item is checked against the paper's own figures and against exact mean-field limits. Where an item depends on our solver, it says so.

1. **Eqs. (8)/(13) as printed are not self-consistent.**
   - The quartic term needs dF0/dK = ⟨U⟩ = t, while the −K dF0/dK term needs ⟨U+U*⟩ = 2t.
   - Read with 2t throughout, β_c becomes 16x smaller (about 0.076 at large N). Read with t throughout, W grows without bound in h.
   - The plotted numbers follow the consistent bound W = ln z0 − ht − ku + (d−1)/2 (βt⁴ + γu⁴). This looks like a notational typo.
2. **The μ defined in eq. (10) is not what Fig. 1 plots.** Fig. 1's plateau is 0.49, which matches Var(cos θ) = 0.5, not eq. (10) = 2. Similarly, the Fig. 2 formula only gives the plotted size if ⟨(U+U†)²⟩ is read as ⟨U²⟩ = u, i.e. C/γ² = ∂(u⁴)/∂γ.
3. **Eq. (14) (a=0.02, b=0.49) overshoots the paper's own Fig. 3 branch-II dots by up to 0.21 (N=11).** The dots fit a≈0.018, b≈0.57. The value a≈0.02 holds only asymptotically, where our kink agrees with eq. (14) at N=15–16.
4. **The paper puts γ_c2(Z6, β=1.4) in three different places:** −0.044/−0.049 (Fig. 4b), −0.097/−0.098 (Fig. 1c arrow) and about −0.15 (Fig. 2 peak). β_c2(Z6) is 1.25–1.26 in Fig. 3 and 1.30 in Fig. 4b. The text's "≈1.3" fits either.
5. **Fig. 1's ordered-phase μ is inconsistent with Fig. 3's branch I under the stated model.**
   - At γ=0, H=0 exactly, so both are fixed by the same Wilson mean-field W.
   - μ(β=1.4, γ=0) = 5.0e-3 requires an effective β of about 1.56. That would put Z6 branch I near 1.02, not the 1.12–1.13 the paper draws.
   - This conclusion comes from our solver. Two independent implementations agree, but it is an inference, not something the paper states.
6. **Fig. 4 misses limits that mean-field theory fixes exactly** (paper values pixel-measured):
   - the β=0 lines are drawn at 0.48 / 0.705 / 0.96, against exact 0.4592 / 0.7305 / 0.9184;
   - the γ→∞ vertical lines are drawn at 0.42 / 0.50 / 0.45, against 0.459;
   - the Z4 γ=0 crossing (0.930) is not twice the Z4 β=0 value (0.96).

   This makes it plausible, but not proven, that the systematic 0.02–0.075 offsets elsewhere in Fig. 4 are also on the paper's side.
7. **The stated reason for H=0 at γ=0** ("one would never observe a variation of (10) with β") is wrong as written: μ varies strongly with β through K. The conclusion H=0 itself is correct, from k = 2(d−1)γu³.
8. **The quoted "~20%" agreement of branch II with the Monte Carlo-based eq. (15) holds only at N=6.** The ratio Fig. 3 / eq. (15) falls from 0.79 at N=6 to 0.54 at N=12.

The "factor 2" claim relating eqs. (14) and (15) is correct (ratio 2.03). The paper-consistency skeptic did not object to items 1–4 or 6–8; item 5 is its own finding.

## 5. Files worth looking at
All under (workflow scratch, not kept) .

**Overlays and comparisons:**
- (workflow scratch, not kept) fig4-phase-diagrams/fig4_overlay_Z4.png
- (workflow scratch, not kept) fig4-phase-diagrams/fig4_overlay_Z6.png
- (workflow scratch, not kept) fig4-phase-diagrams/fig4_overlay_Z8.png
- (workflow scratch, not kept) fig4-phase-diagrams/overlay_all_Hpos.png
- (workflow scratch, not kept) branchII-definition/fig3_branchII_compare.png
- (workflow scratch, not kept) branchII-definition/fig2_compare.png
- (workflow scratch, not kept) branchII-definition/fig1_overlay.png
- (workflow scratch, not kept) branchII-definition/ridges_4_6_8_10_12_14.png

**Code to port into `odaka.py`:**
- (workflow scratch, not kept) branchII-definition/mf.py (analytic derivatives)
- (workflow scratch, not kept) branchII-definition/wilson_axis.py (branch-II crossings: C ridge and kink)
- (workflow scratch, not kept) fig4-phase-diagrams/ours.py (first-order lines with canonicalized solutions)
- (workflow scratch, not kept) fig4-phase-diagrams/lowerline.py (lower line, with and without H≥0)
- (workflow scratch, not kept) fig4-phase-diagrams/constrained.py
- (workflow scratch, not kept) branchI-normalization/bc.py (independent branch-I solver)
- (workflow scratch, not kept) branchI-normalization/variants.py

**Digitized paper data:**
- (workflow scratch, not kept) fig4-phase-diagrams/paper_lines.json
- (workflow scratch, not kept) fig4-phase-diagrams/compare.json
- (workflow scratch, not kept) fig4-phase-diagrams/compare_Hpos.json
- (workflow scratch, not kept) paper-consistency/fig2_digitized.json
- (workflow scratch, not kept) branchII-definition/fig2_paper_pts.npy
- (workflow scratch, not kept) branchII-definition/fig4b_lineII.npy
- (workflow scratch, not kept) branchII-definition/fig4a_lineII.npy

**Equation renders:**
- (workflow scratch, not kept) branchI-normalization/eq2.png
- (workflow scratch, not kept) branchI-normalization/eq8.png
- (workflow scratch, not kept) branchI-normalization/eq13.png

**Skeptic code (independent checks):**
- (workflow scratch, not kept) verify-paper-consistency/ (scale.py and g0.py hold the Fig. 1 1.12x coupling analysis)
- (workflow scratch, not kept) verify-branchII-definition/
- (workflow scratch, not kept) verify-fig4-phase-diagrams/
- (workflow scratch, not kept) verify-branchI-normalization/bcv.py