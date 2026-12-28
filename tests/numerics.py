import json
import math

import mpmath as mp
import numpy as np
from src.base import exact, gate, general, measure, prod, qs, save


def high(n, p, b):
    with mp.workdps(95):
        f = mp.mpf(1) / 3
        v = mp.mpf(str(p))
        q = (1 + 2 * v) / 3

        def probs(n, q):
            a = [(1 - q) ** n]
            for j in range(n):
                a.append(a[-1] * (n - j) * q / ((j + 1) * (1 - q)))
            return a

        h = []
        s = 0
        for x, y in zip(probs(n, f), probs(n - 1, f)):
            s += x
            h.append(min(1, 3 * mp.mpf(str(b)) * s / y))
        h.append(0)
        M = 0
        B = 0
        for j, u in enumerate(probs(n, q)):
            r = mp.mpf(j) / n
            for x, w in [(0, 1 - v), (1, v)]:
                t = max(0, x + r * h[j - 1] * (1 - x) + (1 - r) * h[j] * (-f * 1.5 - x))
                M += u * w * (t - v) ** 2
                B += u * w * (t - v)
        return float(M / (v * (1 - v))), mp.nstr(B, 24)


def run(f):
    rows = []
    for n, p, b, expected in [
        (64, 0.25, 0.01, 0.0787072),
        (64, 0.25, 0.001, 0.2995331),
        (64, 0.25, 0.0001, 0.6004812),
        (1024, 0.01, 0.001, 0.7334644),
        (1024, 0.05, 0.001, 0.2083497),
        (1024, 0.1, 0.001, 0.0080654),
        (1024, 0.25, 0.001, 0.0029297),
        (1024, 0.25, 1e-90, None),
        (256, 0.5, 1e-35, None),
    ]:
        a = exact(p, n, -math.log(b))
        v, bh = high(n, p, b)
        assert abs(v - a["R"]) < 1e-10 and (expected is None or abs(expected - v) < 1e-6)
        rows.append(
            dict(
                n=n,
                p=p,
                b=b,
                reference=expected,
                high_R=v,
                high_bias=bh,
                err=abs(v - a["R"]),
                difference=v - expected if expected else None,
                **a,
            )
        )
    # Run the full count grid for the shrinking target without any archived results.
    n = 16384
    p = 0.1 / math.sqrt(n)
    fixed = exact(p, n, -math.log(0.01))
    scaled = exact(p, n, -math.log(0.01 * p))
    assert round(math.sqrt((1 - p) / p), 2) == 35.76
    assert round(math.sqrt(fixed["mse"]) / p, 2) == 5.33
    assert round(fixed["bias"] / p, 2) == 2.36
    assert round(fixed["R"], 5) == 0.02224 and round(scaled["R"], 5) == 0.98847
    save(f, "regression", rows)
    err = 0.0
    for n in [1, 2, 5, 8]:
        z = np.array(list(prod([-0.5, 1], repeat=n)))
        j = (z == 1).sum(1)
        for L in [0.0, 4.0, 32.0, 900.0, np.inf]:
            t, h = gate(n, L)
            g = general(z, L)
            err = max(err, np.max(abs(g - t.T[j])))
            assert np.all((g >= -1e-13) & (g <= 1 + 1e-13)) and err < 1e-12
            for p in [0.0, 0.25, 1.0]:
                q = qs(p)
                assert (
                    abs(measure(p, g.T, q**j * (1 - q) ** (n - j))["mse"] - exact(p, n, L)["mse"])
                    < 1e-12
                )
                if p in [0, 1]:
                    assert np.isnan(exact(p, n, L)["R"])
    assert np.array_equal(g, np.tile([0.0, 1.0], (len(j), 1)))
    print("regression PASS; max enumeration discrepancy", err, flush=True)
    (f / "checks.json").write_text(json.dumps(dict(enum_max=err, precision=95)))
