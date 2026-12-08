"""The scan stage of diagram.py, one checkpoint file per beta row (for groups where the scan takes days).

    python scan_rows.py NAME ADJ [--np N] [--nb 40] [--ng 45] [--reverse]

Each finished row is written to results/rows/NAME_adjADJ/row_III.pkl and skipped on a restart. When all
rows exist they are assembled into results/NAME_adjADJ_scan.pkl, identical in form to diagram.py's, after
which `diagram.py NAME ADJ --stage edges|triple|plot` continue as usual. --reverse runs the large-beta
rows (the slowest) first.
"""
import argparse, os, pickle, sys
from pathlib import Path
import numpy as np
from multiprocessing import Pool

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2] / "core"))
import diagram as dg  # noqa: E402


def job(args):
    i, b, gs, path = args
    out = dg.row((b, gs, i))
    tmp = path.with_suffix(".tmp"); pickle.dump(out, open(tmp, "wb")); tmp.rename(path)
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("adj", type=int)
    ap.add_argument("--np", type=int, default=os.cpu_count()); ap.add_argument("--nb", type=int, default=40)
    ap.add_argument("--ng", type=int, default=45); ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    bmax, glo, ghi = dg.RANGES.get((a.name, a.adj), dg.RANGES.get(a.name, (16, -20, 6)))
    bs = np.linspace(bmax / a.nb, bmax, a.nb); gs = np.linspace(glo, ghi, a.ng)   # as in diagram.scan
    d = HERE / "results" / "rows" / f"{a.name}_adj{a.adj}"; d.mkdir(parents=True, exist_ok=True)
    todo = [(i, b, gs, d / f"row_{i:03d}.pkl") for i, b in enumerate(bs) if not (d / f"row_{i:03d}.pkl").exists()]
    if a.reverse:
        todo = todo[::-1]
    print(a.name, a.adj, f"{len(todo)} of {a.nb} rows to do", flush=True)
    if todo:
        with Pool(a.np, initializer=dg._init, initargs=(a.name, a.adj)) as P:
            for n, i in enumerate(P.imap_unordered(job, todo, chunksize=1), 1):
                print(a.name, a.adj, f"row {i} done ({n}/{len(todo)})", flush=True)
    rows = [pickle.load(open(d / f"row_{i:03d}.pkl", "rb")) for i in range(a.nb)]
    pickle.dump(dict(bs=bs, gs=gs, rows=rows), open(HERE / "results" / f"{a.name}_adj{a.adj}_scan.pkl", "wb"))
    print(a.name, a.adj, "scan done", flush=True)


if __name__ == "__main__":
    main()
