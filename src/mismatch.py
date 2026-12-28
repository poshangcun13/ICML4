"""Anonymous reporting, feasible endpoints and bias violations (E09)."""

import numpy as np

from src.base import G, gate, logs, measure, pm, rvec, save, tables, testgrid, weights


def endpoints(q, w):
    a = np.min(w)
    b = np.max(w)
    lo = max(0, (q - b) / (1 - b))
    hi = min(1, (q - a) / (1 - a))
    if a == b:
        hi = lo

    def witness(p):
        c = np.zeros(4)
        c[3] = p
        x = (q - p) / (1 - p)
        if a == b:
            c[0] = 1 - p
        else:
            k = 2 - np.argmin(w)
            l = 2 - np.argmax(w)
            c[l] = (1 - p) * np.clip((x - a) / (b - a), 0, 1)
            c[k] = (1 - p) - c[l]
        assert c.min() > -1e-12 and abs(w @ rvec(c) - q) < 1e-13
        return c

    return lo, hi, witness(lo), witness(hi)


def run(f, sm):
    c = G["E09"]
    tables0 = tables(sm)
    output = []
    points = []
    for source, db, key, C in tables0:
        p = C[-1]
        rs = rvec(C)
        for d in c["d"]:
            w = weights(d)
            q = w @ rs
            shift = 1.5 * q - 0.5 - p
            lo, hi, left, right = endpoints(q, w)
            D = hi - lo
            assert D >= 0 and lo - 1e-12 <= p <= hi + 1e-12
            points.append(
                dict(
                    source=source,
                    db=db,
                    table=key,
                    d=d,
                    q=q,
                    plow=lo,
                    phigh=hi,
                    D=D,
                    **{"low" + j: u for j, u in zip(("00", "01", "10", "11"), left)},
                    **{"high" + j: u for j, u in zip(("00", "01", "10", "11"), right)},
                )
            )
            for n in testgrid(c["n"], sm):
                pr = pm(n, q)
                for b in c["b"] + ([c["anchor"][1]] if d == c["anchor"][0] else []):
                    L = -np.log(b)
                    t, h = gate(n, L)
                    met = measure(p, t, pr, h)
                    j = np.arange(n + 1) / n
                    a = np.exp(np.minimum(logs(n) - L, 0))
                    x = j * np.r_[0, a] - 0.5 * (1 - j) * np.r_[a, 0]
                    x[:-1][a < 1] = -b
                    y = 1 - 1.5 * (1 - j) * np.r_[a, 0]
                    eps = pr @ ((1 - p) * np.maximum(0, -x) + p * np.maximum(0, -y))
                    res = met["bias"] - shift * met["h"] - eps
                    assert abs(res) < 2e-11 and 0 <= eps <= b + 2e-11, (d, n, b, res)
                    output.append(
                        dict(
                            source=source,
                            db=db,
                            table=key,
                            n=n,
                            b=b,
                            d=d,
                            p=p,
                            q=q,
                            delta=shift,
                            eps=eps,
                            residual=res,
                            D=D,
                            Db=D / b,
                            lower=max(1 - 2 * b / D, 0) ** 2 if D else np.nan,
                            abs_over_b=met["abs_bias"] / b,
                            violation=met["abs_bias"] > b + 2e-11,
                            **met,
                        )
                    )
    save(f, "endpoints", points)
    t = save(f, "results", output)
    save(
        f,
        "summary",
        t.groupby(["source", "d", "n", "b"])[
            ["violation", "abs_over_b", "R", "lower", "D", "bias", "eps"]
        ]
        .mean()
        .reset_index(),
    )
    return len(t), len(t), 0
