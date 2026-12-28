"""Recreate the activation, marginal-error, clipping and held-out midpoint controls."""

import numpy as np
import pandas as pd
from scipy.stats import binom
from strengthen import OUT, crossings, save, values, weights


def run():
    data = pd.read_csv(OUT / "audit_panel.csv")
    held = pd.read_csv(OUT / "audit_heldout.csv").query("model=='cos'").copy()
    held["db"] = "New"
    panel = pd.concat([data, held], ignore_index=True)
    rows = []
    mids = []
    short = []
    for r in panel.itertuples():
        u = np.array([r.n00, r.n01, r.n10, r.n11], float)
        u /= u.sum()
        p = u[3]
        a, c = u[2] + p, u[1] + p
        assert abs(p - r.p) < 1e-13
        n = 1024
        tg = values(n, 9 * np.log(10))[0]

        def rr(v):
            return ((tg - v) ** 2 * weights(n, v)).sum() / (v * (1 - v))

        qwrong = 0.4 * a + 0.3 * c + 0.3 * (u[0] + p)
        mis = (weights(n, p, qwrong) * (tg - p)).sum()
        q1 = (1 + 2 * p) / 3 + 0.001 * (a - 0.5 * (c + u[0] + p))
        err = abs((weights(n, p, q1) * (tg - p)).sum())
        rows.append(
            dict(
                id=r.id,
                db=r.db,
                model=r.model,
                p=p,
                acc1=1 - a,
                acc2=1 - c,
                avg_acc=1 - (a + c) / 2,
                p_ind=a * c,
                r9=rr(p),
                ind9=rr(a * c),
                wrong_bias=mis,
                minor=err,
            )
        )
        if r.db == "New":
            for size in [256, 1024, 4096]:
                row = crossings(size, p)[0]
                row.update(
                    id=r.id,
                    first_err=abs(row["L50"] - row["first"]),
                    corr_err=abs(row["L50"] - row["corrected"]),
                )
                mids.append(row)
        if r.model != "cos" or r.db == "New":
            continue
        for n in (32, 64, 128, 1024):
            w = weights(n, p)
            j = np.arange(n + 1)
            proj = np.maximum(0, 1.5 * j / n - 0.5)

            def clip_bias(s):
                return np.maximum(0, 0.5 - 1.5 * j / n) @ binom.pmf(j, n, (1 + 2 * s) / 3)

            t = values(n, 3 * np.log(10))[0]
            mse = (w * (t - p) ** 2).sum()
            short.append(
                dict(
                    id=r.id,
                    db=r.db,
                    n=n,
                    p=p,
                    b=0.001,
                    ratio=mse / (p * (1 - p)),
                    mse=mse,
                    proj_mse=(w * (proj - p) ** 2).sum(),
                    worst=clip_bias(0.0),
                    restricted=clip_bias(0.2),
                )
            )
    t = save("panel_controls", rows)
    print(t.groupby(["model", "db"]).mean(numeric_only=True).to_string(float_format="%.8f"))
    k = save("new_crossings", mids)
    print(k.groupby("n")[["first_err", "corr_err", "width_ratio"]].mean())
    print(save("mild", short).groupby("n").mean(numeric_only=True).to_string())


if __name__ == "__main__":
    run()
