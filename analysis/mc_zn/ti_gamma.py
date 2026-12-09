"""Thermodynamic-integration input: <cos 2theta> along gamma at beta = 0 (from gamma = 0, where
ln Z = 4 V ln N exactly), for the free-energy comparison of the flux and no-flux branches.

    python ti_gamma.py N L   ->  raw_ti/gamma_scan_N{N}_L{L}.npz
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mc import ZN

N, L = int(sys.argv[1]), int(sys.argv[2])
gs = np.round(np.arange(0.0, -3.001, -0.05), 3)
z = ZN(N, L, 0.0, 0.0, seed=11); z.hot()
P2 = []
for g in gs:
    z.set_coupling(0.0, g)
    for _ in range(100):
        z.sweep()
    acc = []
    for _ in range(300):
        z.sweep(); t = 2 * np.pi * z.plaq() / N; acc.append(np.cos(2 * t).mean())
    P2.append(np.mean(acc)); print(g, P2[-1], flush=True)
np.savez(Path(__file__).resolve().parent / "raw_ti" / f"gamma_scan_N{N}_L{L}.npz", gamma=gs, P2=np.array(P2))
