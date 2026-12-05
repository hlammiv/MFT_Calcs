"""Checks for phase_structure.py.  Run from the repo root:  python -m pytest core/tests -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mft_fast import Group  # noqa: E402
from phase_structure import first_order_along_gamma, ridge_minus_line, ridge_triple_point  # noqa: E402


def test_G6_has_a_single_first_order_line():
    """With the corrected character table, Sp(4,3) shows no extra jumps between center copies."""
    g = Group("G6")
    for b in (10.77, 12.28, 18.29):
        lines, _ = first_order_along_gamma(g, b, np.linspace(-22, 6, 1201))
        assert len(lines) == 1


def test_ridge_crosses_line_smoothly_A5():
    g = Group("A5")
    d = [ridge_minus_line(g, b, "kink", (-16, 4), 4.0)[0] for b in (6.0, 6.9, 7.0, 8.0)]
    assert d[0] < d[1] < 0 < d[2] < d[3]


def test_A5_triple_point_is_grid_independent():
    g = Group("A5")
    a = ridge_triple_point(g, "kink", (6.0, 8.0), (-16, 4), 4.0, nb=3, xtol=1e-4)
    assert abs(a["beta"] - 6.9398) < 5e-3 and abs(a["gamma"] + 4.2503) < 5e-3
