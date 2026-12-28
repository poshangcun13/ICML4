"""Finite-sample pointwise optimization and primal/dual certificates (E01, E03)."""

import json
import math
import time
from fractions import Fraction
from functools import lru_cache

import clarabel
import mpmath as mp
import numpy as np
from gmpy2 import mpq, mpz
from scipy import sparse
from scipy.stats import binom, norm

from src.base import G, gate, info, measure, pm, prod, qs, save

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


@lru_cache(10)
def testmat(n):
    grid = np.linspace(0, 1, 4097)
    return grid, arr(n, grid)


def arr(n, r):
    w = binom.pmf(np.arange(n + 1)[None, :], n, qs(r)[:, None])
    return np.hstack([w * (1 - r[:, None]), w * r[:, None]])


def qp(n, p, b, pts):
    m = 2 * (n + 1)
    r = np.array([float(x) for x, _ in pts])
    W = arr(n, r)
    a = arr(n, np.array([p]))[0]
    # Optimize t-X to preserve a feasible zero at small tolerances.
    x = np.repeat([0.0, 1.0], n + 1)
    eye = sparse.eye(m)
    A = sparse.vstack([W, -W, eye, -eye], format="csc")
    h = np.r_[np.full(2 * len(pts), b), 1 - x, x]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 120
    settings.tol_gap_abs = 1e-11
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-11
    settings.max_threads = 1
    res = clarabel.DefaultSolver(
        sparse.diags(2 * a, format="csc"),
        2 * a * (x - p),
        A,
        h,
        [clarabel.NonnegativeConeT(len(h))],
        settings,
    ).solve()
    t = np.clip(np.array(res.x) + x, 0, 1)
    lam = np.array(res.z[: len(pts)]) - np.array(res.z[len(pts) : 2 * len(pts)])
    assert np.isfinite(t).all() and np.isfinite(lam).all()
    return t, dict(zip(pts, lam)), str(res.status)


def bound(n, p, blo, bhi, group, points, cert):
    t0 = time.perf_counter()
    b = float(blo)
    v = p * (1 - p)
    p0 = frac(p)
    L = -math.log(b)
    w = pm(n, qs(p))
    g, h = gate(n, L)
    gm = measure(p, g, w, h)
    lower = mpq(0)
    upper = gate_bound(n, p0, blo)
    best = g
    tag = "gate"
    B = None
    alpha = None
    grid, mat = testmat(n)
    status = ""
    sub = 0
    pts = list(points)
    if group == "D":
        pts = sorted(set(pts + [(mpq(i, 32), mpq(0)) for i in range(33)]))
    if group == "A":
        best = np.full_like(g, p)
        upper = mpq(0)
        tag = "constant"
        alpha = 1
        B = mpq(0)
        status = "analytic"
        it = 0
    else:
        for it in range(7 if group == "D" else 1):
            raw, prices, status = qp(n, p, b, pts)
            ll = dual(n, p0, bhi, prices)
            if ll >= lower:
                lower = ll
                cert["dual"] = [[str(r), str(dr), float(f).hex()] for (r, dr), f in prices.items()]
            u = np.rint(raw * int(T)).astype(np.int64)
            if group == "D":
                B, sub = certify(n, u, int(b * T), 9 if it == 0 else 15)
            else:
                B = finite_bound(n, u, pts)
            alpha = min(mpq(1), blo / B) if B else mpq(1)
            y, d = alpha.numerator, alpha.denominator
            U = [y * int(k) + (d - y) * int(i > n) * T for i, k in enumerate(u)]
            ub = upper_obj(n, p0, U, T * d)
            if ub < upper:
                upper = ub
                tag = "table"
                best = np.array([float(mpq(k, T * d)) for k in U]).reshape(2, -1)
                cert.update(u=u.tolist(), alpha=str(alpha), B=str(B))
            if group != "D" or float(upper - lower) / v <= 0.001:
                break
            from scipy.signal import find_peaks

            err = abs(mat @ raw - grid)
            idx = find_peaks(err)[0]
            extra = [(frac(grid[i]), mpq(0)) for i in idx if err[i] > b * 1.000001]
            pts2 = sorted(set(pts + extra))
            if len(pts2) == len(pts):
                break
            pts = pts2
    assert lower <= upper, (n, p, b, lower, upper)
    cert.update(
        n=n, p=p, lo=str(blo), hi=str(bhi), lower=str(lower), upper=str(upper), tag=tag, group=group
    )
    m = measure(p, best, w)
    gap = float(upper - lower) / v
    gl = gm["mse"]
    mr = np.max(abs(mat @ best.ravel() - grid))
    return dict(
        group=group,
        lb=float(lower) / v,
        ub=float(upper) / v,
        width=gap,
        gate_R=gm["R"],
        gate_bias=gm["bias"],
        gain_lo=max(0, 1 - float(upper) / gl),
        gain_hi=max(0, 1 - float(lower) / gl),
        candidate=tag,
        certificate="rational_bracket",
        solver=status,
        iterations=it + 1,
        subdivisions=sub,
        raw_B=float(B),
        raw_mix=float(alpha),
        grid_max_bias=mr,
        outer_grid_bias=mr if group != "D" else np.nan,
        proof_bound=b
        if tag == "gate"
        else (0 if tag == "constant" else float(frac(cert["B"]) * frac(cert["alpha"]))),
        seconds=time.perf_counter() - t0,
        **m,
    )


def item(args):
    path, e, n, p, k, t = args
    name = f"{n}_{p}_{k}_{t}"
    dest = path / (name + ".json")
    if dest.exists():
        return
    z0 = inputs(n, p, k, t)
    rows = []
    skip = []
    certs = []
    if z0 is None:
        skip.append(dict(n=n, p=p, kind=k, value=t, reason="L<0"))
    else:
        blo, bhi = z0
        L = -np.log(float(blo))
        K, s = info(p)
        z = (L - n * K) / (s * np.sqrt(n))
        pts = [(frac(p), mpq(0)), (mpq(0), mpq(0))]
        for g in ["D"] if e == "E01" else ["A", "B", "C1", "C2", "C3", "C4", "D"]:
            if g.startswith("C"):
                a = G["E03"]["u"][int(g[-1]) - 1]
                for u in [a, -a]:
                    r, dr = tilt(n, p, u)
                    if not 0 <= r <= 1:
                        skip.append(
                            dict(n=n, p=p, kind=k, value=t, reason="outside p", u=u, pu=float(r))
                        )
                    else:
                        pts.append((r, dr))
            cert = {}
            result = bound(n, p, blo, bhi, g, pts if g != "D" else pts[:2], cert)
            rows.append(
                dict(
                    n=n,
                    p=p,
                    kind=k,
                    value=t,
                    L=L,
                    b=float(blo),
                    z=z,
                    Phi=norm.cdf(z),
                    two_law_ref=p * norm.cdf(z) / (1 - (1 - p) * norm.cdf(z)),
                    **result,
                )
            )
            certs.append(cert)
        assert all(
            max(r["lb"] for r in rows[: i + 1]) <= u["ub"] + 1e-13 for i, u in enumerate(rows)
        )
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps([rows, skip, certs]))
    tmp.replace(dest)


def run(f, sm):
    from concurrent.futures import ProcessPoolExecutor

    e = f.name
    c = G[e]
    path = f / "certificates"
    path.mkdir(exist_ok=True)
    jobs = [
        (path, e, n, p, k, t)
        for n, p in prod(c["n"], c["p"])
        for k in ["b", "z"]
        for t in c[k]
        if not sm or (n == 64 and p == 0.25 and (k == "b" or t == 0))
    ]
    jobs.sort(key=lambda a: (a[2] != 64 or a[3] != 0.25, a[4] != "b"))
    if sm:
        for j in jobs:
            item(j)
    else:
        with ProcessPoolExecutor(5) as pool:
            for i, _ in enumerate(pool.map(item, jobs)):
                if i % 10 == 0:
                    print(e, i, len(jobs), flush=True)
    rows = []
    ex = []
    for a in sorted(path.glob("*.json")):
        r, x, _ = json.loads(a.read_text())
        rows += r
        ex += x
    df = save(f, "results", rows)
    save(f, "excluded", ex or [dict(reason="none")])
    return len(jobs), len(df.query("group=='D'")), sum(x["reason"] == "L<0" for x in ex)
