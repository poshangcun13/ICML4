"""Finite count risk, crossover, sampling perturbations, and continuous-law checks.
Run from any working directory. All outputs are conditional on fixed error tables.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_legendre
from scipy.stats import binom, norm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/original"
C = dict(
    seeds=[84203, 84211, 84221, 84223],
    replicates=20000,
    continuous_per_seed=1024,
    panel_n=[256, 1024, 4096],
    deltas=[-0.10, -1 / 15, -0.05, -0.01, -0.001, 0, 0.001, 0.01, 0.05, 1 / 15, 0.10],
    calibration_m=[64, 256, 1024, 4096],
    levels=[0.1, 0.5, 0.9],
    continuous_n=[32, 128, 512],
    continuous_z=[-1, 0, 1],
    python=sys.version.split()[0],
    scipy=scipy.__version__,
    numpy=np.__version__,
    pandas=pd.__version__,
)


def save(name, rows):
    t = pd.DataFrame(rows)
    t.to_csv(OUT / (name + ".csv"), index=False)
    return t


def info(q):
    return q * np.log(3 * q) + (1 - q) * np.log(1.5 * (1 - q)), np.sqrt(q * (1 - q)) * np.log(
        2 * q / (1 - q)
    )


@lru_cache(maxsize=20)
def terms(n):
    j = np.arange(n)
    g = (
        np.log(3)
        + np.logaddexp.accumulate(binom.logpmf(j, n, 1 / 3))
        - binom.logpmf(j, n - 1, 1 / 3)
    )
    return g, np.arange(n + 1) / n


def values(n, L, k=1):
    g, f = terms(n)
    a = np.exp(np.minimum(g - L, 0))
    # j successes: remove a zero or remove a one. Pad only unused entries.
    h0 = np.append(a, 1.0)
    h1 = np.insert(a, 0, 0.0)
    h = f * h1 + (1 - f) * h0
    raw0 = f * h1 - 0.5 * (1 - f) * h0
    T = np.clip(raw0 + (1 - h) * (np.arange(k + 1) / k)[:, None], 0, 1)
    T[0, h0 < 1] = 0  # in exact arithmetic raw0=-b until saturation
    return T, h


def weights(n, p, q=None, k=1):
    if q is None:
        q = (1 + 2 * p) / 3
    return np.outer(binom.pmf(np.arange(k + 1), k, p), binom.pmf(np.arange(n + 1), n, q))


def test_power(n, b, p):
    # NP test, choosing boundary from survival probabilities avoids 1-b cancellation.
    j = np.arange(n + 1)
    h = np.where(binom.sf(j, n, 1 / 3) <= b)[0][0]
    alpha = (b - binom.sf(h, n, 1 / 3)) / binom.pmf(h, n, 1 / 3)
    assert -1e-10 <= alpha <= 1 + 1e-10
    q = (1 + 2 * p) / 3
    return h, alpha, binom.sf(h, n, q) + alpha * binom.pmf(h, n, q)


def perturb(panel):
    rows = []
    cal = []
    for n in (1024, 4096):
        for d in [9, 90]:
            T, g = values(n, d * np.log(10))
            for r in panel.itertuples():
                p = r.p
                r1, r2, r3 = p + r.q10, p + r.q01, p + r.q00
                q0 = (1 + 2 * p) / 3
                slope = r1 - (r2 + r3) / 2
                assert abs((r1 + r2 + r3) / 3 - q0) < 1e-12
                j = np.arange(n + 1)
                loss = (1 - p) * (T[0] - p) ** 2 + p * (T[1] - p) ** 2
                gain = (1 - p) * T[0] + p * T[1] - p
                for delta in C["deltas"]:
                    q = q0 + delta * slope
                    w = binom.pmf(j, n, q)
                    shift = 1.5 * delta * slope
                    bias = w @ gain
                    eps = bias - shift * (w @ g)
                    assert -1e-12 < eps < 10.0**-d + 1e-12
                    rows.append(
                        dict(
                            id=r.id,
                            db=r.db,
                            p=p,
                            n=n,
                            b=10.0**-d,
                            delta=delta,
                            q=q,
                            drift=shift,
                            bias=bias,
                            abs_bias=abs(bias),
                            usage=w @ g,
                            correction=eps,
                            mse=w @ loss,
                            center=n * info(q)[0],
                        )
                    )
                # Calibration of the sampler: realized weight B/m used for every row.
                if d == 9 and n == 1024:
                    for m in C["calibration_m"]:
                        v = np.arange(m + 1)
                        w = binom.pmf(v, m, 1 / 3)
                        # Tail error in any bounded expectation is at most omitted mass.
                        take = w > 1e-18
                        qs = q0 + (v[take] / m - 1 / 3) * slope
                        prob = binom.pmf(j, n, qs[:, None])
                        cond = prob @ gain
                        cal.append(
                            dict(
                                id=r.id,
                                m=m,
                                p=p,
                                omitted=w[~take].sum(),
                                bias=w[take] @ cond,
                                mean_abs_cond=w[take] @ abs(cond),
                                rms_cond=np.sqrt(w[take] @ cond**2),
                                mse=w[take] @ (prob @ loss),
                            )
                        )
    a = save("weight_error", rows)
    print(a.query("n==1024 and b>1e-12").groupby("delta")[["abs_bias", "mse", "center"]].mean())
    print(save("calibration", cal).groupby("m")[["bias", "mean_abs_cond", "mse"]].mean())


def crossings(n, p, replicate=False, ix=0):
    q = (1 + 2 * p) / 3
    K, s = info(q)
    base = n * K
    scale = s * np.sqrt(n)
    approx = base + np.log(2 / (1 - q)) + 0.5 * np.log(2 * np.pi * n * q * (1 - q))
    W = [weights(n, p)]
    if replicate:
        for seed in C["seeds"]:
            rng = np.random.default_rng([seed, ix, n])
            j = rng.binomial(n, q, C["replicates"])
            x = rng.binomial(1, p, C["replicates"])
            W.append(
                np.bincount(j + (n + 1) * x, minlength=2 * (n + 1)).reshape(2, -1) / C["replicates"]
            )
    W = np.array(W).reshape(len(W), -1) / (p * (1 - p))

    def ratio(L):
        return W @ ((values(n, L)[0] - p) ** 2).ravel()

    grid = np.linspace(0, approx + 6 * scale + 16, 241)
    risk = np.array([ratio(L) for L in grid])
    result = []
    for i in range(len(W)):
        row = dict(
            n=n,
            p=p,
            K=K,
            s=s,
            first=base,
            corrected=approx,
            seed=0 if i == 0 else C["seeds"][i - 1],
            min_step=np.diff(risk[:, i]).min(),
        )
        for y in C["levels"]:
            ind = np.flatnonzero(risk[:, i] >= y)
            assert len(ind) > 0 and ind[0] > 0
            l = ind[0]
            row["L" + str(int(100 * y))] = brentq(
                lambda L: ratio(L)[i] - y, grid[l - 1], grid[l], xtol=1e-9
            )
        row.update(width=row["L90"] - row["L10"], pred_width=2 * norm.ppf(0.9) * scale)
        row.update(width_ratio=row["width"] / row["pred_width"])
        result.append(row)
    return result


def thresholds(panel):
    rows = []
    for ix, r in enumerate(panel.itertuples()):
        for n in C["panel_n"]:
            res = crossings(n, r.p, True, ix)
            for x in res:
                x.update(
                    id=r.id,
                    db=r.db,
                    ix=ix,
                    exact=res[0]["L50"],
                    mc_err=abs(res[0]["L50"] - x["L50"]),
                    first_err=abs(x["L50"] - x["first"]),
                    corr_err=abs(x["L50"] - x["corrected"]),
                )
                rows.append(x)
    t = save("thresholds", rows)
    for k in [t[t.seed == 0], t[t.seed > 0]]:
        print(
            k.groupby("n")[
                ["L50", "mc_err", "first_err", "corr_err", "width", "pred_width", "width_ratio"]
            ]
            .mean()
            .to_string()
        )
        print("grid min step", k.min_step.min())


def scaling():
    rows = []
    curves = []
    p = 0.25
    q = 0.5
    K, s = info(q)
    for n in [2**j for j in range(7, 17)]:
        w = weights(n, p)

        def err(L):
            return (w * (values(n, L)[0] - p) ** 2).sum()

        row = crossings(n, p)[0]
        row.update(
            audit=p * (1 - p),
            lo=err(n * K * 0.5),
            hi=err(n * K * 1.5),
            oracle=2.25 * q * (1 - q) / n,
        )
        rows.append(row)
        if n in [256, 1024, 4096, 65536]:
            for z in np.linspace(-3.5, 3.5, 141):
                L = n * K + z * s * np.sqrt(n)
                if L >= 0:
                    curves.append(
                        dict(p=p, n=n, z=z, L=L, ratio=err(L) / (p * (1 - p)), limit=norm.cdf(z))
                    )
    print(save("scaling", rows)[["n", "lo", "hi", "oracle", "L50", "width_ratio"]])
    save("curves", curves)


def continuous():
    rows = []
    for endpoint in [0, 1]:
        if endpoint:
            p, t, K, s = 0.5, 2.0, np.log(3.0) - 0.5, 0.5
        else:

            def integ(fn):
                return quad(fn, -0.5, 1, epsabs=1e-12)[0] / 1.5

            p = 0.25
            t = brentq(lambda u: integ(lambda z: z / (1 + u * z)), 0.01, 1.99999)
            K = integ(lambda z: np.log1p(t * z))
            s = np.sqrt(integ(lambda z: (np.log1p(t * z) - K) ** 2))
        for n in C["continuous_n"]:
            nodes, w = roots_legendre(n // 2)
            nodes += 1
            for seed in C["seeds"]:
                rng = np.random.default_rng([seed, n, endpoint, 777])
                samples = []
                for _ in range(C["continuous_per_seed"] // 16):
                    u = rng.random((16, n))
                    Z = 1.5 * (np.sqrt(u) if endpoint else u) - 0.5
                    g = 1 + Z[:, :, None] * nodes
                    lg = np.log(g).sum(axis=1) + np.log(w)
                    pivot = lg.max(axis=1, keepdims=True)
                    logA = (
                        np.log(n) + pivot + np.log((np.exp(lg - pivot)[:, None, :] / g).sum(axis=2))
                    )
                    losses = []
                    for z in C["continuous_z"]:
                        L = n * K + z * s * np.sqrt(n)
                        if L < 0:
                            losses.append(np.full(len(u), np.nan))
                            continue
                        h = np.exp(np.minimum(logA - L, 0))
                        a = (h * Z).mean(1)
                        a1 = a + 1 - h.mean(1)
                        assert a.min() >= -np.exp(-L) - 1e-10 and a1.max() <= 1 + 1e-10
                        loss = (
                            (1 - p) * (a.clip(0, 1) - p) ** 2 + p * (a1.clip(0, 1) - p) ** 2
                        ) / (p * (1 - p))
                        losses.append(loss)
                    samples.append(np.array(losses).T)
                m = np.concatenate(samples)
                for z, v in zip(C["continuous_z"], m.T):
                    if np.isnan(v[0]):
                        continue
                    rows.append(
                        dict(
                            endpoint=endpoint,
                            p=p,
                            t=t,
                            K=K,
                            s=s,
                            n=n,
                            seed=seed,
                            z=z,
                            ratio=v.mean(),
                            sd=v.std(ddof=1),
                            N=len(v),
                            target=norm.cdf(z),
                        )
                    )
    d = save("continuous", rows)
    print(d.groupby(["endpoint", "n", "z"]).ratio.mean().unstack())


if __name__ == "__main__":
    panel = pd.read_csv(OUT / "audit_panel.csv").query("model=='cos'").reset_index(drop=True)
    assert len(panel) == 61 and panel.id.nunique() == 61
    (OUT / "config.json").write_text(json.dumps(C, indent=2))
    thresholds(panel)
    scaling()
    perturb(panel)
    continuous()
