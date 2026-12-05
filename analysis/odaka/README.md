# Reproduction of Odaka & Fukugita, Nucl. Phys. B220 (1983) 471

Z_N mean field with a fluctuation order parameter (Wilson + charge-2 "square Wilson" action),
reproduced with `core/mft_fast.py`.

    python analysis/odaka/odaka.py core analysis/odaka/figures     # ~2 min; writes figures + results.json

- `odaka.py` — Figs. 1–4 of the paper with our solver, overlaid on the digitized paper values.
  Branch II is located two ways: the *kink* (max over gamma of -d² ln mu/dgamma²) and the
  *C ridge* (max of C/gamma² = 4u³ du/dgamma). Use the kink: the C ridge fails for N >= 13.
- `results.json` — every number quoted in the comparison (branch I/II on the Wilson axis,
  Fig. 1/2 values, Fig. 4 lines).
- `reconcile/REPORT.md` — item-by-item reconciliation with the paper (conventions, bugs we
  fixed in the first comparison, statements in the paper that appear wrong).
- `reconcile/data/` — pixel-digitized paper values (±0.01).

Summary: branch I agrees to 1–2 % at every N, branch II (kink) to 3 % for N = 8–12. An
independent from-scratch solver reproduced every number to <= 5e-4. The remaining differences are
traced to the paper (Fig. 1 internally inconsistent, Fig. 4 misses exact mean-field limits by up to
0.044, eq. (14) over-rounded, no error bars); its lower first-order lines are best explained by a
restriction H >= 0. The full side-by-side note with the adversarial review is in the (private)
paper repository, `notes/odaka_comparison.pdf`.
