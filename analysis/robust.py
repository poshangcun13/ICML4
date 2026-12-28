"""Construct same-report alternatives and verify a finite robust lower bound."""

import numpy as np
import pandas as pd
from strengthen import OUT, save, values, weights

N = 1024


def run():
    out = []
    for r in pd.read_csv(OUT / "audit_panel.csv").query("model=='cos'").itertuples():
        p = r.p
        for d in [1e-10, 1e-9, 1e-8, 1e-6, 1e-3, 1e-2]:
            b = 1e-9
            radius = min(p, d * (1 - p) / (2 / 3 + d))
            delta = []
            for x in (p - radius, p + radius):
                a = (2 / 3) * (p - x) / (1 - x)
                assert abs(a) <= d + 1e-14
                W = np.array([1 / 3 + a, 1 / 3 - a / 2, 1 / 3 - a / 2])
                assert min(W) >= 0 and abs(W @ np.array([1, x, x]) - (1 + 2 * p) / 3) < 1e-14
                delta.append(a)
            lower = max(1 - b / radius, 0) ** 2
            eta = 1.5 * d
            alpha = min(1, (b - b / N) / eta)
            T = values(N, np.log(N / b))[0]
            candidate = alpha * T + (1 - alpha) * np.array([0.0, 1.0])[:, None]
            risk = np.sum(weights(N, p) * (candidate - p) ** 2) / (p * (1 - p))
            assert risk + 1e-13 >= lower
            out.append(
                dict(
                    id=r.id,
                    db=r.db,
                    p=p,
                    d=d,
                    n=N,
                    b=b,
                    radius=radius,
                    delta_minus=delta[0],
                    delta_plus=delta[1],
                    lower=lower,
                    eta=eta,
                    alpha=alpha,
                    candidate=risk,
                )
            )
    t = save("robust", out)
    print(
        t.groupby("d")
        .agg({"lower": ["min", "mean"], "candidate": "mean"})
        .to_string(float_format="%.10f")
    )


if __name__ == "__main__":
    run()
