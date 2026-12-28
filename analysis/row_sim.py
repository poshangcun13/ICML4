"""Literal row-level resampling. Auxiliary probabilities never enter the simulator."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from strengthen import OUT, save, values

N = 1024
B = 4096
SEED = 102847


def run():
    panels = pd.read_csv(OUT / "audit_panel.csv").query("model=='cos'")
    rows = []
    for i, r in enumerate(panels.itertuples()):
        rng = np.random.default_rng([SEED, i])
        cum = np.cumsum([r.n00, r.n01, r.n10, r.n11])

        def draw(size):
            return np.searchsorted(
                cum, rng.integers(cum[-1], size=size, dtype=np.int32), side="right"
            )

        p = r.p
        X = (draw(B) == 3).astype(int)
        counts = []
        for _ in range(B // 256):
            e = draw((256, N))
            # select error 1, error 2, or agreement and discard the source.
            W = np.choose(
                rng.integers(3, size=e.shape, dtype=np.int8),
                [e >= 2, e % 2 == 1, (e == 0) | (e == 3)],
            )
            counts.extend(W.sum(axis=1))
        counts = np.array(counts)

        def risk(L):
            loss = (values(N, L)[0][X, counts] - p) ** 2 / (p * (1 - p))
            return loss.mean(), loss.std(ddof=1) / np.sqrt(B)

        grid = np.arange(0, 351)
        roots = []
        for L in grid:
            if risk(L)[0] >= 0.5:
                roots.append(brentq(lambda a: risk(a)[0] - 0.5, L - 1, L))
                break
        assert len(roots) == 1
        u, s = risk(9 * np.log(10))
        v, t = risk(90 * np.log(10))
        rows.append(
            dict(
                id=r.id,
                ix=i,
                db=r.db,
                p=p,
                seed=SEED,
                B=B,
                n=N,
                L50=roots[0],
                est_p=X.mean(),
                est_q=counts.mean() / N,
                r9=u,
                se9=s,
                r90=v,
                se90=t,
            )
        )
    t = save("row_simulation", rows)
    ref = pd.read_csv(OUT / "thresholds.csv").query("seed==0 and n==1024")
    q = t.merge(ref, on="id", suffixes=["", "_ref"])
    print(t.groupby("db")[["r9", "r90"]].mean())
    print(
        "Mean L50",
        q.L50.mean(),
        "MAE vs. sum, KL, heuristic",
        *[abs(q.L50 - q[c]).mean() for c in ["exact", "first", "corrected"]],
    )
    print(
        "MCSE of pooled L50 MAE not assumed. Fixed-budget pooled MCSE",
        *[np.linalg.norm(q[c]) / len(q) for c in ["se9", "se90"]],
    )


if __name__ == "__main__":
    run()
