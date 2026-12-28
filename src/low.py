"""Fixed and shrinking joint error rates (E02)."""

import numpy as np
from scipy.stats import binom

from src.base import G, exact, info, qs, save, testgrid


def run(f, sm):
    c = G["E02"]
    rows = []
    for n in testgrid(c["n"], sm):
        for mode, v in [("fixed", p) for p in c["p"]] + [("moving", u) for u in c["c"]]:
            p = v if mode == "fixed" else v / np.sqrt(n)
            K, s = info(p)
            for kind, a in [("b", b) for b in c["b"]] + (
                [("bp", a) for a in c["relative"]] if mode == "moving" else []
            ):
                b = a if kind == "b" else a * p
                w = binom.pmf(np.arange(n + 1), n, qs(p))
                rows.append(
                    dict(
                        mode=mode,
                        value=v,
                        p=p,
                        n=n,
                        nK=n * K,
                        K=K,
                        s=s,
                        kind=kind,
                        level=a,
                        b=b,
                        b_over_p=b / p,
                        mass_err=abs(w.sum() - 1),
                        **exact(p, n, -np.log(b)),
                    )
                )
    d = save(f, "results", rows)
    a = []
    for key, x in d.groupby(["mode", "value", "kind", "level"]):
        for r in [0.5, 0.1]:
            y = x[x.R < r]
            a.append(
                dict(
                    zip(["mode", "value", "kind", "level"], key),
                    r=r,
                    first_n=y.n.min(),
                    reached=bool(len(y)),
                )
            )
    save(f, "first", a)
    return len(d), len(d), 0
