# Re-evaluate the recorded primal and dual witnesses. No optimization needed.
import csv
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import numpy as np

os.chdir(Path(__file__).resolve().parents[1])
G = json.loads(Path("data/grid.json").read_text())
Path("audit").mkdir(exist_ok=True)


def save(f, t, rows):
    with open("audit/" + f.name + "_" + t + ".csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


from fractions import Fraction

from gmpy2 import mpq, mpz

mp.iv.dps = 115
mp.mp.dps = 125
S = mpz(1) << 420
T = mpz(1) << 59


def frac(x):
    if isinstance(x, mpq):
        return x
    a = Fraction(str(x))
    return mpq(a.numerator, a.denominator)


def enclose(v):
    # outward bracket on the 90-decimal lattice
    lo = int(mp.floor(mp.mpf(v.a) * 10**90)) - 1
    hi = int(mp.ceil(mp.mpf(v.b) * 10**90)) + 1
    assert hi - lo <= 5
    return mpq(lo, 10**90), mpq(hi, 10**90)


def inputs(n, p, key, value):
    v = mp.iv
    q = (1 + 2 * v.mpf(str(p))) / 3
    if key == "z":
        K = q * v.ln(3 * q) + (1 - q) * v.ln(1.5 * (1 - q))
        s = v.sqrt(q * (1 - q)) * v.ln(2 * q / (1 - q))
        L = n * K + v.mpf(str(value)) * v.sqrt(n) * s
        if L < 0:
            return None
        a, b = enclose(v.exp(-L))
    else:
        a = b = frac(value)
    return a, b


def tilt(n, p, u):
    v = mp.iv
    q = (1 + 2 * v.mpf(str(p))) / 3
    z = v.ln(q / (1 - q)) + v.mpf(str(u)) / v.sqrt(n * q * (1 - q))
    a, b = enclose((3 / (1 + v.exp(-z)) - 1) / 2)
    return (a + b) / 2, (b - a) / 2


@lru_cache(5000)
def weights_int(n, r):
    # floor(S * Pr(X=x,J=j)) by integer recurrence at rational r
    y, d = r.numerator, r.denominator
    a = d + 2 * y
    c = 2 * (d - y)
    if not c:
        return (mpz(0),) * (2 * n + 1) + (S,)
    den = d * (3 * d) ** n
    coeff = c**n
    arr = []
    arr1 = []
    for j in range(n + 1):
        arr.append((coeff * (d - y) * S) // den)
        arr1.append((coeff * y * S) // den)
        if j < n:
            coeff = coeff * (n - j) * a // ((j + 1) * c)
    return tuple(arr + arr1)


def dual(n, p, bb, lam):
    # box infimum of Lagrangian. variable t; all polynomial coeffs on common integer scale
    a = weights_int(n, p)
    d, y = p.denominator, p.numerator
    debt = mpq(0)
    v = [mpz(0)] * len(a)
    for (r, dr), f in lam.items():
        k = mpz(round(float(f) * 2**90))
        if not k:
            continue
        # k positive => E t-r<=b. Account for rounding each probability down.
        row = weights_int(n, r)
        v = [u + k * w for u, w in zip(v, row)]
        debt += k * r + abs(k) * (bb + (n + 2) * dr + mpq(len(v), S))
    mul = mpz(1) << 90
    total = mpz(0)
    for w, u in zip(a, v):
        # min_{0<=t<=1} W*(d*t-y)^2 + u*d^2*t
        W = w * mul
        B = u * d * d - 2 * W * y * d
        A = W * d * d
        total += W * y * y
        if B < 0:
            total += A + B if -B >= 2 * A else -(B * B + 4 * A - 1) // (4 * A)
    return max(mpq(0), (mpq(total, S * d * d) - debt) / mul)


def upper_obj(n, p, u, den):
    # rational risk upper bound at table u/den
    a = weights_int(n, p)
    d, y = p.denominator, p.numerator
    return mpq(sum((v + 1) * (mpz(k) * d - y * den) ** 2 for k, v in zip(u, a)), S * (den * d) ** 2)


def gate_bound(n, p, b):
    # b rational rounded down; never build a tiny b in binary64
    F = mpz(1) << 190
    c = mpz(0)
    h = []
    import math

    for j in range(n):
        c += math.comb(n, j) * mpz(2) ** (n - j)
        h.append(
            min(
                F,
                (F * c * b.numerator)
                // (math.comb(n - 1, j) * mpz(2) ** (n - 1 - j) * b.denominator),
            )
        )
    h.append(mpz(0))
    u = [max(0, 2 * j * h[j - 1] - (n - j) * h[j]) for j in range(n + 1)]
    u += [max(0, 2 * n * F - 3 * (n - j) * h[j]) for j in range(n + 1)]
    return upper_obj(n, p, u, 2 * n * F) + mpq(4, F)


@lru_cache(10)
def matrix(n):
    return [
        [mpz(math.comb(n - i, j - i)) << (n - j) for j in range(i, n + 1)] for i in range(n + 1)
    ]


def berk(n, u):
    # control coefficients in p, using J|K=i = i + Bin(n-i,1/3)
    a, b = [], []
    for i, col in enumerate(matrix(n)):
        a.append(sum(mpz(int(k)) * w for k, w in zip(u[i : n + 1], col)) * 3**i)
        b.append(sum((mpz(int(k)) - T) * w for k, w in zip(u[n + 1 + i :], col)) * 3**i)
    a.append(0)
    b.insert(0, 0)
    D = (n + 1) * mpz(3) ** n
    return np.array(
        [int(((n + 1 - i) * x + i * y) // D) for i, (x, y) in enumerate(zip(a, b))], dtype=np.int64
    )


def certify(n, u, goal, depth):
    # directed dyadic subdivision. A coefficient at level j is in [v,v+1+j*(n+1)]/T
    C = berk(n, u)
    stack = [(C, 0, 0.0, 1.0)]
    top = 0
    num = 0
    while stack:
        a, j, l, r = stack.pop()
        num += 1
        bound = max(-int(a.min()), int(a.max()) + 1 + j * (n + 1))
        if (
            j >= depth
            or bound <= max(goal, top)
            or bound - max(abs(int(a[0])), abs(int(a[-1]))) <= 2 + j * (n + 1)
        ):
            top = max(top, bound)
            continue
        left = np.empty_like(a)
        right = left.copy()
        left[0] = a[0]
        right[-1] = a[-1]
        for i in range(1, len(a)):
            a = (a[1:] + a[:-1]) >> 1
            left[i] = a[0]
            right[-1 - i] = a[-1]
        stack.extend([(left, j + 1, l, (l + r) / 2), (right, j + 1, (l + r) / 2, r)])
    return mpq(top, T), num


def finite_bound(n, u, pts):
    vals = []
    for r, dr in pts:
        v = sum(int(k) * a for k, a in zip(u, weights_int(n, r)))
        vals.append(abs(mpq(v, T * S) - r) + mpq(len(u), S) + (n + 2) * dr)
    return max(vals)


def replay(f):
    audit = []
    for file in sorted((f / "certificates").glob("*.json")):
        rows, _, certs = json.loads(file.read_text())
        v = f / "refinement" / file.name
        extra = json.loads(v.read_text()) if v.exists() else {}
        for x, c in zip(rows, certs):
            g = c["group"]
            n, p = c["n"], c["p"]
            p0 = frac(p)
            lo = frac(c["lo"])
            hi = frac(c["hi"])
            assert inputs(n, p, x["kind"], x["value"]) == (lo, hi)
            pts = [(p0, mpq(0)), (mpq(0), mpq(0))]
            if g.startswith("C"):
                for u in G["E03"]["u"][: int(g[-1])]:
                    for sign in [1, -1]:
                        r, dr = tilt(n, p, sign * u)
                        if 0 <= r <= 1:
                            pts.append((r, dr))
            gupper = gate_bound(n, p0, lo)
            # Each leave-one-out weight at lo is rounded down by <2^-190.
            # Gate outputs change by <=1.5 times relative budget change (clipping is 1-Lipschitz).
            dlen = mpq(4, mpz(1) << 190)
            gglo = gupper - 2 * dlen - mpq(len(weights_int(n, p0)), S) - 3 * (hi - lo) / lo
            gghi = gupper + 3 * (hi - lo) / lo
            assert gglo > 0
            for which in ["base", "improved"] if g in extra else ["base"]:
                mod = extra.get(g, {}) if which == "improved" else {}
                e = {**c, **mod}
                prices = {(frac(r), frac(dr)): float.fromhex(a) for r, dr, a in e.get("dual", [])}
                if g == "D":
                    assert all(0 <= k <= 1 and not dr for k, dr in prices)
                else:
                    assert set(prices) <= set(pts)
                assert dual(n, p0, hi, prices) == frac(e["lower"])
                if "U" in e:
                    u = list(map(mpz, e["U"]))
                    den = mpz(e["den"])
                    for r, dr in pts:
                        b0 = abs(mpq(sum(j * k for j, k in zip(weights_int(n, r), u)), S * den) - r)
                        assert b0 + mpq(len(u), S) + (n + 2) * dr <= lo
                elif "u" in e:
                    y = np.asarray(e["u"], dtype=np.int64)
                    B = frac(e["B"])
                    a = frac(e["alpha"])
                    assert 0 <= a <= 1 and a * B <= lo
                    if g == "D":
                        assert B in [certify(n, y, int(float(lo) * T), d)[0] for d in (9, 15)]
                    else:
                        assert B >= finite_bound(n, y, pts)
                    den = T * a.denominator
                    u = [
                        a.numerator * int(k) + (a.denominator - a.numerator) * int(i > n) * T
                        for i, k in enumerate(y)
                    ]
                else:
                    u = None
                if u is not None:
                    assert len(u) == 2 * (n + 1) and 0 <= min(u) <= max(u) <= den
                    up = upper_obj(n, p0, u, den)
                elif g == "A":
                    up = mpq(0)
                else:
                    up = gate_bound(n, p0, lo)
                assert up == frac(e["upper"]) and up >= frac(e["lower"])
                audit.append(
                    dict(
                        file=file.name,
                        group=g,
                        round=which,
                        verified=True,
                        gain_lo=max(0, float(1 - up / gglo)),
                        gain_hi=float(1 - frac(e["lower"]) / gghi),
                        lb=float(frac(e["lower"])) / (p * (1 - p)),
                        ub=float(up) / (p * (1 - p)),
                    )
                )
    a = save(f, "replay", audit)
    print(f.name, "verified", len(a), flush=True)


if __name__ == "__main__":
    for e in ["E01", "E03"]:
        replay(Path("data") / e)
