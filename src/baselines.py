"""Bias calibration and comparisons at a common tolerance (E05)."""

import itertools
import math
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from gmpy2 import mpq, mpz
from scipy.stats import binom

from src.base import G, exact, pm, prod, qs, save, stats, testgrid


@lru_cache(50000)
def left(m, i, d):
    # Exact expected negative part of the mean at p=i/d
    a = mpz(d + 2 * i)
    c = mpz(2 * (d - i))
    v = c**m
    h = mpz(0)
    if c == 0:
        return mpq(0)
    for j in range((m + 2) // 3):
        h += (m - 3 * j) * v
        v = v * (m - j) * a // ((j + 1) * c)
    return mpq(h, 2 * m * mpz(3 * d) ** m)


@lru_cache(100000)
def tail(m, k, i, d):
    a = mpz(d + 2 * i)
    c = mpz(2 * (d - i))
    if k <= 0:
        return mpq(1)
    if k > m:
        return mpq(0)
    if not c:
        return mpq(1)
    v = mpz(math.comb(m, k)) * a**k * c ** (m - k)
    z = v
    for j in range(k, m):
        v = v * (m - j) * a // ((j + 1) * c)
        z += v
    return mpq(z, mpz(3 * d) ** m)


def proof(m, l, k, b):
    stack = [(0, 1)]
    top = mpq(0)
    while stack:
        i, d = stack.pop()
        x = left(l, i, d)
        ub = x * tail(m, k, i + 1, d) if x > b else x
        if ub <= b:
            top = max(top, ub)
        elif x * tail(m, k, i, d) > b or d >= 16384:
            return None
        else:
            stack.extend([(i * 2 + 1, 2 * d), (i * 2, 2 * d)])
    return top


@lru_cache(None)
def calib(m, l, b):
    target = mpq(str(b)) if "e" not in str(b) else mpq(1, round(1 / b))
    lo = -1
    hi = m + 1
    while hi - lo > 1:
        k = (hi + lo) // 2
        if proof(m, l, k, target) is None:
            lo = k
        else:
            hi = k
    return hi, float(proof(m, l, hi, target))


def moment(l, p):
    w = pm(l, qs(p))
    c = np.maximum(0, 1.5 * np.arange(l + 1) / l - 0.5)
    return w @ c, w @ (c * c)


def cross(n, p, b, sizes):
    # T_i = X + I_i(C_i-X), same X, different independent held-out folds.
    q = qs(p)
    means = []
    cuts = []
    bounds = []
    e = 0.0
    e2 = 0.0
    for l in sizes:
        k, B = calib(n - l, l, b)
        cuts.append(k)
        bounds.append(B)
        a = binom.sf(k - 1, n - l, q)
        mu, v = moment(l, p)
        means.append((mu - p) * a)
        e += p + a * (mu - p)
        e2 += p + a * (v - p)

    def joint(l, k, h, t):
        s = n - l - h
        w = pm(s, q)
        u = np.arange(s + 1)

        def sums(d, threshold):
            x = pm(d, q)
            c = np.maximum(0, 1.5 * np.arange(d + 1) / d - 0.5)

            def sf(y):
                return np.r_[np.cumsum(y[::-1])[::-1], 0.0][(threshold - u).clip(0, d + 1)]

            return sf(x), sf(x * c)

        a, b1 = sums(l, t)
        c, d = sums(h, k)
        return w @ (b1 * d - p * (b1 * c + a * d) + p * a * c)

    for i, j in itertools.combinations(range(len(sizes)), 2):
        l, h = sizes[i], sizes[j]
        a = binom.sf(cuts[i] - 1, n - l, q)
        c = binom.sf(cuts[j] - 1, n - h, q)
        xy = (
            p
            + p * (means[i] - a * (1 - p))
            + p * (means[j] - c * (1 - p))
            + joint(l, cuts[i], h, cuts[j])
        )
        e2 += 2 * xy
    s = len(sizes)
    return (
        stats(p, e2 / s**2 - 2 * p * e / s + p * p, e / s - p),
        np.mean(bounds),
        "|".join(map(str, cuts)),
    )


def run(f, sm):
    c = G["E05"]
    rows = []
    o = f.parent / "E01/results.csv"
    opt = pd.read_csv(o).query("kind=='b'") if o.exists() else pd.DataFrame()
    jobs = list(prod(testgrid(c["n"], sm), c["p"], c["b"]))
    for n, p, b in jobs:
        v = p * (1 - p)
        t = time.perf_counter()

        def rec(name, z, B, cut="", status="binary_proof"):
            nonlocal t
            rows.append(
                dict(
                    n=n,
                    p=p,
                    b=b,
                    method=name,
                    **z,
                    bound=B,
                    cut=cut,
                    status=status,
                    feasible=B <= b + 1e-16,
                    seconds=time.perf_counter() - t,
                )
            )
            t = time.perf_counter()

        rec("audit", stats(p, v, 0), 0, status="analytic")
        mu, m2 = moment(n, p)
        B = float(left(n, 0, 1))
        m = m2 - 2 * mu * p + p * p
        rec("clip", stats(p, m, mu - p), B)
        a = min(1, b / B)
        rec("mix", stats(p, (1 - a) ** 2 * v + a * a * m, a * (mu - p)), min(b, B), a)
        for x in c["split"]:
            l = n - int(x * n)
            k, w = calib(n - l, l, b)
            pr = binom.sf(k - 1, n - l, qs(p))
            z, y = moment(l, p)
            rec(
                "split" + str(x),
                stats(p, v * (1 - pr) + pr * (y - 2 * z * p + p * p), pr * (z - p)),
                w,
                k,
            )
        for m in c["folds"]:
            sizes = [len(h) for h in np.array_split(np.arange(n), m)]
            z, w, k = cross(n, p, b, sizes)
            rec("cross" + str(m), z, w, k)
        g = exact(p, n, -np.log(b))
        rec("gate", stats(p, g["mse"], g["bias"]), b, status="analytic")
        if len(opt):
            y = opt[(opt.n == n) & (opt.p == p) & (opt.b == b)]
            if len(y):
                x = y.iloc[0]
                assert abs(x.gate_R - g["R"]) < 1e-10
                rec("oracle_upper", stats(p, x.mse, x.bias), b, status="pointwise_only")
        if n == 32:
            # Independent enumeration over the two fold counts and shared binary X.
            j = np.arange(17)
            w = pm(16, qs(p))
            C = np.maximum(0, 1.5 * j / 16 - 0.5)
            k = calib(16, 16, b)[0]
            risk = 0
            for x, px in [(0, 1 - p), (1, p)]:
                R = np.where(j[None, :] >= k, C[:, None], x)
                risk += px * (w @ (((R + R.T) / 2 - p) ** 2) @ w)
            assert (
                abs(risk - next(z["mse"] for z in reversed(rows) if z["method"] == "cross2"))
                < 1e-12
            )
    d = save(f, "results", rows)
    t = d[d.status != "pointwise_only"]
    a = []
    for name, h in [
        ("unconstrained", t),
        ("valid", t[t.feasible]),
        ("oracle_split", t[t.method.str.startswith("split")]),
    ]:
        u = h.loc[h.groupby(["p", "n", "b"]).R.idxmin()].copy()
        u["set"] = name
        a.append(u)
    save(f, "winners", pd.concat(a))
    return len(jobs), len(jobs), 0
