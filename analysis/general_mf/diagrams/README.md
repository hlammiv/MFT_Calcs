# General mean-field phase diagrams

Phase diagrams of the general (non-class) mean field for Z_N and the discrete subgroups of SU(2), SU(3)
and SU(4), in the (beta, gamma) plane of the fundamental + adjoint action.

Pipeline, for one group NAME and adjoint choice ADJ:

1. `diagram.py NAME ADJ --stage scan|edges|triple|plot` - global scan from generic and subgroup starts,
   boundary points between grid neighbours, solved triple points. For slow groups `scan_rows.py`
   runs the scan stage with one checkpoint per beta row.
2. `trace.py NAME ADJ` - re-minimizes each point from its neighbours' states until the phase map is
   settled, then resolves every boundary on a finer grid. Checkpoints after each sweep; `--resume`
   continues (and adopts states found by the spot-check).
3. `spotcheck.py NAME_adjADJ` - independent check: boundary points and a random 15% of the interior
   are re-minimized from fresh random, subgroup and phase-representative starts.
4. `postprocess.py [NAME_adjADJ ...]` - names the phases (disordered, ordered, links on a subgroup H,
   non-class), draws `figures/clean/`, finds triple points, writes `results/summary.{json,md}`.
5. `panels.py`, `phase_table.py` - the multi-panel figures (`figures/panels/`) and the LaTeX phase
   table (`results/phase_table.tex`).

The intermediate states (`results/*.pkl`) are not in the repository (about 1 GB).

Caveat: phases are found by minimization from generic, subgroup and neighbouring starts. A phase
reached from none of these would not appear.
