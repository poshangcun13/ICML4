"""Score distributions, pilot grids and Monte Carlo risk transitions (E04)."""

import math

import mpmath as mp
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import beta
from scipy.stats import norm

from src.base import G, integrate, prod, rng, save, testgrid


def finite(l):
    if l == "three":
        return [-0.5, 0.25, 1], [0.2, 0.6, 0.2]
    if l == "five":
        return np.linspace(-0.5, 1, 5), [0.1, 0.2, 0.4, 0.2, 0.1]
    if l == "skew":
        return [-0.5, 11 / 38], [0.05, 0.95]
    if l.startswith("eps"):
        return 0.25 + np.array([-1, 1]) * 10.0 ** (-int(l[-1])), [0.5, 0.5]
    if l == "constant":
        return [0.25], [1.0]


def mix(l):
    return {"uniform": [(1, 1, 1)], "beta55": [(5, 5, 1)], "mix": [(2, 10, 0.5), (10, 2, 0.5)]}[l]


def true(l):
    if finite(l):
        z, w = map(np.array, finite(l))
        E = lambda fun: np.dot(w, [fun(x) for x in z])
        edge = np.min(z) > -0.5 and E(lambda x: x / (1 + 2 * x)) >= 0
    else:

        def density(u):
            return sum(w * u ** (a - 1) * (1 - u) ** (b - 1) / beta(a, b) for a, b, w in mix(l))

        def E(fun):
            return quad(
                lambda u: fun(1.5 * u - 0.5) * density(u), 0, 1, epsabs=5e-14, epsrel=5e-13
            )[0]

        edge = l == "beta55"
    p = E(lambda x: x)
    t = 2 if edge else brentq(lambda t: E(lambda x: x / (1 + t * x)), 0, 2 - 1e-4, xtol=1e-14)
    K = E(lambda x: math.log1p(t * x))
    s = math.sqrt(E(lambda x: (math.log1p(t * x) - K) ** 2))
    v = E(lambda x: (x - p) ** 2)
    err = np.nan
    if not finite(l):
        with mp.workdps(46):

            def F(fun):
                return mp.quad(
                    lambda u: (
                        fun(mp.mpf("1.5") * u - mp.mpf(".5"))
                        * sum(
                            w * u ** (a - 1) * (1 - u) ** (b - 1) / mp.beta(a, b)
                            for a, b, w in mix(l)
                        )
                    ),
                    [0, 0.25, 1],
                )

            h = (
                mp.mpf(2)
                if edge
                else mp.findroot(
                    lambda t: F(lambda z: z / (1 + t * z)), (t - 0.04, t + 0.04), solver="secant"
                )
            )
            H = F(lambda z: mp.log(1 + h * z))
            err = max(
                abs(float(x) - y)
                for x, y in zip(
                    [
                        h,
                        H,
                        mp.sqrt(F(lambda z: (mp.log(1 + h * z) - H) ** 2)),
                        F(lambda z: z),
                        F(lambda z: (z - 0.25) ** 2),
                    ],
                    [t, K, s, p, v],
                )
            )
            assert err < 1e-10
    assert abs(p - 0.25) < 1e-12
    return dict(law=l, p=p, variance=v, t=t, K=K, s=s, hp_err=err, boundary=edge)


def draw(l, n, R, gen):
    if finite(l):
        z, w = finite(l)
        return np.tile(z, (R, 1)), gen.multinomial(n, w, R)
    a, b, _ = mix(l)[0]
    u = gen.beta(a, b, (R, n)) if l != "uniform" else gen.random((R, n))
    if l == "mix":
        u = np.where(gen.integers(2, size=u.shape), u, 1 - u)
    return 1.5 * u - 0.5, None


def block(z, c, n, ls, first):
    m = min(n // 2, 96)
    a = integrate(z, m, c)
    check = 0.0
    if first:
        dif = abs(a[:4] - integrate(z[:4], n // 2, None if c is None else c[:4]))
        check = float((dif if c is None else dif[c[:4] > 0]).max())
    a2 = integrate(z, min(n // 2 + 6, 144), c)
    diff = float((abs(a2 - a) if c is None else abs(a2 - a)[c > 0]).max())
    if max(check, diff) > 1e-8:
        a = integrate(z, n // 2, c)
        a2 = integrate(z, n // 2 + 4, c)
        diff = float((abs(a2 - a) if c is None else abs(a2 - a)[c > 0]).max())
    assert diff < 1e-7
    v = []
    for L in ls:
        h = np.exp(np.minimum(0.0, a2 - L))
        if c is not None:
            h *= c
        h /= n
        x = (h * z).sum(1)
        y = x + 1 - h.sum(1)
        assert x.min() >= -np.exp(-L) - 1e-8 and y.max() < 1.0000001
        x = np.clip(x, 0, 1)
        y = np.clip(y, 0, 1)
        risk = (0.75 * (x - 0.25) ** 2 + 0.25 * (y - 0.25) ** 2) / 0.1875
        v.append([risk.mean(), (0.75 * x + 0.25 * y).mean() - 0.25, h.sum(1).mean()])
    return np.array(v), diff, check


def cross(xx, yy, r):
    i = np.flatnonzero(yy >= r)
    if len(i) == 0:
        return np.nan
    k = i[0]
    if k == 0:
        return xx[0]
    return xx[k - 1] + (xx[k] - xx[k - 1]) * (r - yy[k - 1]) / (yy[k] - yy[k - 1])


def job(args):
    folder, n, par, sm = args
    l = par["law"]
    f = folder / (l + "_" + str(n) + ".csv")
    if f.exists():
        return
    K = par["K"]
    s = par["s"]
    mu = n * K
    sd = s * np.sqrt(n)
    grid = np.array(G["E04"]["z"]) * sd + mu if sd else np.array([])
    grid = grid[grid >= 0]
    # Pilot for locating extra L points only. Separate seed and samples from reported estimates.
    ls = np.unique(np.r_[grid, np.maximum(0, mu + np.arange(-6, 13)), 0.0, mu + max(20, sd * 6)])
    a, b = draw(l, n, 32, rng(4, l, n, "pilot"))
    t = block(a, b, n, ls, True)[0][:, 0]
    extra = []
    for r in [0.1, 0.5, 0.9]:
        v = cross(ls, t, r)
        if np.isfinite(v):
            extra.extend(np.maximum(0, v + np.linspace(-0.6, 0.6, 9)))
    ls = np.unique(np.r_[ls, extra])
    batches = []
    mx = 0
    hp = 0
    for size in [128] if sm or not s else G["mc"]:
        while len(batches) * 128 < size:
            z, c = draw(l, n, 128, rng(4, l, n, len(batches)))
            # avoid a three-dimensional tensor larger than a few tens of MB
            a = []
            for j in range(0, 128, 16 if n == 1024 and c is None else 128):
                end = j + (16 if n == 1024 and c is None else 128)
                u, d, ch = block(
                    z[j:end], None if c is None else c[j:end], n, ls, not batches and j == 0
                )
                mx = max(mx, d)
                hp = max(hp, ch)
                a.append(u)
            batches.append(np.mean(a, axis=0))
        B = np.array(batches)
        res = B.mean(0)
        se = B.std(0, ddof=1) / np.sqrt(len(B)) if len(B) > 1 else np.zeros_like(res)
        if (1.96 * se[:, 0]).max() <= 0.01:
            break
    out = []
    for L, (r, b, h), (sr, sb, _) in zip(ls, res, se):
        z = (L - mu) / sd if sd else np.nan
        out.append(
            dict(
                law=l,
                n=n,
                L=L,
                b=np.exp(-L),
                z=z,
                main=bool(L in grid),
                Phi=norm.cdf(z),
                nK=mu,
                reps=size if s else 0,
                method="MC_X_integrated" if s else "constant_exact",
                R=r,
                mse=0.1875 * r,
                bias=b,
                abs_bias=abs(b),
                h=h,
                se=sr,
                se_bias=sb,
                lo=r - 1.96 * sr,
                hi=r + 1.96 * sr,
                paired_vs_X=r - 1,
                delta_lo=r - 1 - 1.96 * sr,
                delta_hi=r - 1 + 1.96 * sr,
                wide=1.96 * sr > 0.01,
                quad_logdiff=mx,
                exact_subset_diff=hp,
            )
        )
    save(folder, f.stem, out)


def run(f, sm):
    from concurrent.futures import ProcessPoolExecutor

    c = G["E04"]
    pars = [true(l) for l in c["laws"]]
    save(f, "laws", pars)
    sub = f / "parts"
    sub.mkdir(exist_ok=True)
    jobs = [(sub, n, a, sm) for n, a in prod(testgrid(c["n"], sm), pars)]
    with ProcessPoolExecutor(3) as pool:
        for i, _ in enumerate(pool.map(job, jobs)):
            print("law", i, flush=True)
    df = save(f, "results", pd.concat(pd.read_csv(x) for x in sorted(sub.glob("*.csv"))))
    rows = []
    excluded = []
    for (l, n), t in df.groupby(["law", "n"]):
        d = t[t.main]
        if l != "constant":
            for z in c["z"]:
                if not np.isclose(d.z, z).any():
                    excluded.append(dict(law=l, n=n, z=z, reason="L<0"))
        v = dict(
            law=l, n=n, nK=t.nK.iloc[0], max_deviation=abs(d.R - d.Phi).max(), wide=t.wide.sum()
        )
        for key, r in [("10", 0.1), ("50", 0.5), ("90", 0.9)]:
            for col in ["R", "lo", "hi"]:
                v[key + col] = cross(t.L.values, t[col].values, r)
        v.update(
            shift=v["50R"] - v["nK"],
            width=v["90R"] - v["10R"],
            width_lo=v["90hi"] - v["10lo"],
            width_hi=v["90lo"] - v["10hi"],
            reason="not bracketed"
            if np.isnan(v["90R"])
            else ("left endpoint already above" if v["10R"] == 0 else ""),
        )
        rows.append(v)
    save(f, "crossings", rows)
    save(f, "excluded", excluded or [{"reason": "none"}])
    return len(jobs), len(rows), 0
