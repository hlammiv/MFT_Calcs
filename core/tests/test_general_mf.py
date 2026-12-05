"""Checks for general_mf.py.  Run from the repo root:  python -m pytest core/tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from general_mf import GenMF, match  # noqa: E402
from mft_fast import Group  # noqa: E402


@pytest.mark.parametrize("name", ["BT", "S108", "A5", "SL2_9_d_C2"])
def test_matrices_are_a_faithful_unitary_special_embedding(name):
    r = match(name)
    DF = r["DF"]
    assert len(DF) == sum(__import__("json").load(open(Path(__file__).resolve().parents[1] / "group_files" / "groups.json"))[name]["SIZE"])
    assert np.abs(np.einsum("gij,gkj->gik", DF, DF.conj()) - np.eye(DF.shape[1])).max() < 1e-10
    assert np.abs(np.linalg.det(DF) - 1).max() < 1e-10


@pytest.mark.parametrize("name,b,ga", [("BT", 3.0, -1.0), ("A5", 6.0, -2.0), ("S108", 5.0, 1.0)])
def test_class_ansatz_is_a_stationary_point_with_the_same_F(name, b, ga):
    r = match(name)
    gm = GenMF(r["DF"], r["DA"])
    g = Group(name)
    R = g.solve([b], [ga])
    fF = np.real(np.trace(r["DF"], axis1=1, axis2=2)) / gm.nF
    fA = np.real(np.trace(r["DA"], axis1=1, axis2=2)) / gm.nA
    F, grad = gm.fg(R["h"][0, 0] * fF + R["k"][0, 0] * fA, b, ga)
    assert abs(F - R["F"][0, 0]) < 1e-9 and np.abs(grad).max() < 1e-9


def test_A5_ridge_triple_point_is_preempted_by_the_A4_subgroup_phase():
    """At the A5 3^(0) ridge triple point, links spread uniformly over A4 beat the class ansatz:
    F_A4 = -4 ln 12 - 6 beta / 4 (the 4-dim irrep restricts to A4 as 1 + 3, the adjoint stays irreducible)."""
    r = match("A5")
    gm = GenMF(r["DF"], r["DA"])
    b, ga = 6.94, -4.25
    F_class = Group("A5").solve([b], [ga])["F"][0, 0]
    rng = np.random.default_rng(0)
    best = min(gm.minimize(th, b, ga)[0] for th in gm.starts(rng, 30, 6 * b))
    assert F_class - best > 3.0
    assert best <= -4 * np.log(12) - 1.5 * b + 1e-9
