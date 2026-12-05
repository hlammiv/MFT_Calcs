"""Checks for mft_fast.py.  Run from the repo root:  python -m pytest core/tests -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import differential_evolution

CORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CORE))
from mft_fast import Group, order_parameter  # noqa: E402

GROUPS = ["BT", "BO", "S108", "S1080", "A5", "2_A7", "G6", "Z3", "Z6"]


@pytest.mark.parametrize("name", GROUPS)
def test_gradient_matches_finite_difference(name):
    g = Group(name)
    rng = np.random.default_rng(1)
    for h, k, b, ga in rng.uniform([-20, -20, 0, -5], [20, 20, 10, 5], size=(5, 4)):
        e = 1e-6
        fd = [(g.free_energy(h + e, k, b, ga) - g.free_energy(h - e, k, b, ga)) / (2 * e),
              (g.free_energy(h, k + e, b, ga) - g.free_energy(h, k - e, b, ga)) / (2 * e)]
        np.testing.assert_allclose(g.gradient(h, k, b, ga), fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("name,legacy", [("BT", False), ("S1080", False), ("A5", True), ("Z6", False)])
def test_global_minimum_against_differential_evolution(name, legacy):
    g = Group(name, legacy=legacy)
    betas, gammas = np.linspace(0, 11, 23), np.linspace(-6, 4, 21)
    R = g.solve(betas, gammas)
    assert np.all(np.isfinite(R["F"]))
    rng = np.random.default_rng(0)
    for i, j in zip(rng.integers(0, len(betas), 6), rng.integers(0, len(gammas), 6)):
        b, ga = betas[i], gammas[j]
        hm = 6 * b * g.t_max**3 + 1
        km = 6 * abs(ga) * g.u_max**3 + 1
        de = differential_evolution(lambda x: g.free_energy(x[0], x[1], b, ga), [(-hm, hm), (-km, km)],
                                    popsize=60, tol=1e-12, seed=0, polish=True)
        assert R["F"][i, j] <= de.fun + 1e-7, (b, ga, R["F"][i, j], de.fun)


def test_reproduces_stored_A5_run_where_old_bounds_were_harmless():
    f = CORE.parent / "Data_Files" / "data_ANALYSIS_for_A5_trialNum142.json"
    if not f.exists():
        pytest.skip("stored data not present")
    D = json.load(open(f))
    g = Group("A5", adj_idx=0, legacy=True)
    betas, gammas = np.array(D["beta_range"]), np.array(D["gamma_range"][0])
    R = g.solve(betas, gammas)
    mu_old = np.array(D["order_parameter"])
    pos = R["gamma"] >= 0  # old code restricted k >= 0, which is only harmless for gamma >= 0
    assert np.max(np.abs(order_parameter(R) - mu_old)[pos]) < 2e-3


def test_boundaries_independent_of_grid_spacing():
    g = Group("A5", legacy=True)
    betas = np.linspace(7.8, 9.5, 12)
    fine = g.boundaries(g.solve(betas, np.linspace(-11.8, 3.8, 400)))
    coarse = g.boundaries(g.solve(betas, np.linspace(-11.8, 3.8, 50)))
    fo, co = fine[fine[:, 2] == 1], coarse[coarse[:, 2] == 1]
    assert len(fo) == len(co) > 0
    for b, ga in co[:, :2]:
        assert np.min(np.abs(fo[fo[:, 0] == b, 1] - ga)) < 1e-10


@pytest.mark.parametrize("N", range(2, 15))
def test_ZN_solves_everywhere(N):
    g = Group(f"Z{N}")
    R = g.solve(np.linspace(0, 6, 30), np.linspace(-3, 3, 30))
    assert np.all(np.isfinite(R["F"]))


@pytest.mark.parametrize("name", ["Z6", "BT"])
def test_symmetric_copies_are_not_reported_as_boundaries(name):
    g = Group(name)
    assert g.h_symmetric
    R = g.solve(np.linspace(0, 11, 40), np.linspace(-6.8, 6.8, 120))
    assert np.all(R["h"] >= 0)
    bnd = g.boundaries(R)
    per_beta = np.unique(bnd[:, 0], return_counts=True)[1] if len(bnd) else np.array([0])
    assert per_beta.max() <= 3


@pytest.mark.parametrize("name", ["Z6", "Z4", "BT", "S108"])
def test_analytic_derivatives_match_finite_differences(name):
    g = Group(name)
    R = g.solve(np.linspace(0.5, 6, 8), np.linspace(-1, 1, 7))
    h, k, b, ga = (R[q].ravel() for q in ("h", "k", "beta", "gamma"))
    D = g.derivs(h, k, b, ga)
    e = 1e-6
    for var in ("beta", "gamma"):
        db, dg = (e, 0) if var == "beta" else (0, e)
        hp, kp, _, okp = g.newton(h, k, b + db, ga + dg)
        hm, km, _, okm = g.newton(h, k, b - db, ga - dg)
        ok = okp & okm
        _, tp, up = g.moments(hp, kp)
        _, tm, um = g.moments(hm, km)
        np.testing.assert_allclose(D[f"du_d{var}"][ok], ((up - um) / (2 * e))[ok], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(D[f"dt_d{var}"][ok], ((tp - tm) / (2 * e))[ok], rtol=1e-4, atol=1e-6)


def test_Z4_k_sign_canonical_at_h0():
    g = Group("Z4")
    assert g.k_symmetric_at_h0
    R = g.solve(np.linspace(0, 1.9, 40), np.linspace(-0.8, 0.8, 60))
    assert np.all(R["k"][np.abs(R["h"]) < 1e-9] >= 0)


def _all_reps():
    D = json.load(open(CORE / "group_files" / "groups.json"))
    for name, G in D.items():
        A = G["ADJOINT_REP"]
        for i, a in enumerate(A if isinstance(A[0], list) else [A]):
            yield name, i, np.real(np.array(G["FUNDAMENTAL_REP"], complex)), np.real(np.array(a, complex)), \
                np.array(G["SIZE"], float)


@pytest.mark.parametrize("name,i,F,A,S", list(_all_reps()), ids=lambda x: str(x) if isinstance(x, (str, int)) else "")
def test_character_tables_are_orthogonal(name, i, F, A, S):
    """Re chi_F and chi_A are real parts of nontrivial irreducible characters, so they are orthogonal to
    the trivial character and to each other. Caught a sign typo in G6 (class 15 of the fundamental)."""
    N = S.sum()
    assert abs(S @ F) / N < 1e-9
    assert abs(S @ A) / N < 1e-9
    assert abs(S @ (F * A)) / N < 1e-9
