"""Disclosure, conditional thinning and paired simulation of projected estimates (E08)."""

import numpy as np
import pandas as pd
from scipy.stats import binom

from src.base import (
    G,
    exact,
    gate,
    pm,
    prod,
    qs,
    rng,
    rvec,
    save,
    stats,
    tables,
    testgrid,
    weights,
)


def conditional(f, sets, ns, c):
    # Determine retained sample sizes needed for the mixture. Never truncate based on table p.
    mass = {}
    for n, d, rho in prod(ns, c["d"], c["rho"]):
        rate = 3 * rho * weights(d).min()
        v = pm(n, rate)
        ids = np.where(v > 1e-20)[0]
        omitted = abs(v[np.where(v <= 1e-20)]).sum()
        assert omitted < 1e-15
        mass[n, d, rho] = (ids, v[ids], omitted)
    allm = np.unique(np.concatenate([v[0] for v in mass.values()]))
    p = np.array([r[3][3] for r in sets])
    q = qs(p)
    arr = np.zeros((max(ns) + 1, len(c["b"]), len(p), 3))
    file = f / "mixture.npz"
    if file.exists():
        x = np.load(file)
        assert np.array_equal(x["p"], p)
        return x["data"], mass
    for m in allm:
        if m % 400 == 0:
            print("retained", m)
        j = np.arange(m + 1)
        c0 = binom.logpmf(j, m, 0.5)
        A = np.exp(
            c0
            + (
                j[None, :] * np.log(2 * q[:, None])
                + (m - j[None, :]) * np.log(2 * (1 - q[:, None]))
            )
        )
        assert abs(A.sum(1) - 1).max() < 1e-9
        A /= A.sum(1, keepdims=True)
        for i, b in enumerate(c["b"]):
            t, h = gate(m, -np.log(b))
            r, u, y, v, hh = (A @ np.stack([*t, *(t**2), h]).T).T
            mean = (1 - p) * r + p * u
            arr[m, i] = np.column_stack(((1 - p) * y + p * v - 2 * p * mean + p * p, mean - p, hh))
            if m in ns:
                for k in [0, len(p) - 1]:
                    assert abs(exact(p[k], m, -np.log(b))["mse"] - arr[m, i, k, 0]) < 1e-11
    np.savez(file, data=arr, p=p)
    return arr, mass


def sample(n, d, rho, key, C, sm):
    p = C[-1]
    r = rvec(C)
    w = weights(d)
    # replicate batches share the same channel and retained indicators across methods and b.
    # multinomial cells: marked + source 1, marked + other, marked zero, unmarked +, unmarked zero
    q = w @ r
    probs = np.array(
        [
            rho * w[0] * r[0],
            rho * (w[1:] @ r[1:]),
            rho * (1 - q),
            (1 - rho) * q,
            (1 - rho) * (1 - q),
        ]
    )
    assert abs(probs.sum() - 1) < 1e-12
    batch = []
    acc = 0
    for size in [4096] if sm else G["mc"]:
        while len(batch) * 4096 < size:
            gen = rng(8, key, n, d, rho, len(batch))
            a, b, u, v, _ = gen.multinomial(n, probs, 4096).T
            count = a + b + u
            # Acceptance check generated on the same marked positive counts; zeros integrated over hidden category.
            zero_keep = w.min() * sum(1 - r) / (1 - q)
            acc += sum(
                gen.binomial(a, w.min() / w[0]) + b + gen.binomial(u, np.clip(zero_keep, 0, 1))
            )
            W = a + b + v
            weighted = 0.5 * (a / w[0] + b / w[1])
            estimates = np.stack(
                [
                    weighted / np.maximum(1, count) - 0.5,
                    weighted / (rho * n) - 0.5,
                    1.5 * W / n - 0.5 + (weighted - 1.5 * (a + b)) / (rho * n),
                ]
            )
            z = np.clip(estimates, 0, 1)
            loss = (z - p) ** 2 / (p * (1 - p))
            bias = z - p
            loss[0, count == 0] = 1
            bias[0, count == 0] = 0
            vals = np.vstack(
                [loss, bias, loss - loss[2], (z != estimates).astype(float), estimates - p]
            )
            batch.append(vals.reshape(len(vals), 16, 256).mean(2).T)
        x = np.vstack(batch)
        mu = x.mean(0)
        se = x.std(0, ddof=1) / np.sqrt(len(x))
        if max(se[:3]) * 1.96 <= 0.01:
            break
    rate = 3 * rho * w.min()
    obs = acc / (size * n)
    ser = np.sqrt(rate * (1 - rate) / (size * n))
    assert abs(obs - rate) < 7 * ser + 1e-10
    return mu.reshape(5, 3), se.reshape(5, 3), size, obs, ser


def job(args):
    f, n, d, sm = args
    out = f / "parts" / f"{n}_{d}.csv"
    if out.exists():
        return
    c = G["E08"]
    rows = []
    for _, _, key, C in tables(sm):
        for rho in c["rho"][1:]:
            mu, se, B, obs, ser = sample(n, d, rho, key, C, sm)
            for j, m in enumerate(["label_only", "IPW", "augmented"]):
                w = weights(d)
                a = 1 / (2 * w) - 1.5
                lo = min(-0.5, 1 + a.min() / rho)
                hi = max(1, 1 + a.max() / rho)
                assert abs(1.5 * (w @ rvec(C)) - 0.5 + (w * a) @ rvec(C) - C[3]) < 1e-12
                rows.append(
                    dict(
                        table=key,
                        n=n,
                        d=d,
                        rho=rho,
                        method=m,
                        reps=B,
                        obs_rate=obs,
                        rate_se=ser,
                        R=mu[0, j],
                        bias=mu[1, j],
                        R_se=se[0, j],
                        bias_se=se[1, j],
                        delta_aug=mu[2, j],
                        delta_se=se[2, j],
                        clip_rate=mu[3, j],
                        raw_bias=mu[4, j] if j else np.nan,
                        score_lower=lo if j == 2 else -0.5,
                        score_upper=hi if j == 2 else 0.5 / w.min() / (rho if j == 1 else 1) - 0.5,
                    )
                )
    save(out.parent, out.stem, rows)


def run(f, sm):
    from concurrent.futures import ProcessPoolExecutor

    c = G["E08"]
    sets = tables(sm)
    ns = testgrid(c["n"], sm)
    (f / "parts").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(job, (f, n, d, sm)) for n, d in prod(ns, c["d"])]
        arr, mass = conditional(f, sets, ns, c)
        for j in jobs:
            j.result()
    mc = pd.concat(
        pd.read_csv(x, float_precision="round_trip") for x in sorted((f / "parts").glob("*.csv"))
    )
    mc["rate"] = 3 * mc.rho * (1 / 3 - mc.d / 2)
    mc["z_rate"] = (mc.obs_rate - mc.rate) / mc.rate_se.replace(0, np.nan)
    mc["delta_lo"] = mc.delta_aug - 1.96 * mc.delta_se
    mc["delta_hi"] = mc.delta_aug + 1.96 * mc.delta_se
    save(f, "paired_mc", mc)
    idx = {k: g for k, g in mc.groupby(["table", "n", "d", "rho"])}
    rows = []
    for i, (source, db, key, C) in enumerate(sets):
        p = C[3]
        ra = p * (1 - p)
        for n, d in prod(ns, c["d"]):
            q = weights(d) @ rvec(C)
            for j, b in enumerate(c["b"]):
                vs = arr[n, j, i]
                re = vs[0]
                g = exact(p, n, -np.log(b), q)
                for rho in c["rho"]:
                    rate = 3 * rho * min(weights(d))

                    def rec(
                        method,
                        mse,
                        bias,
                        guarantee,
                        protocol="changed",
                        eff=n,
                        h=np.nan,
                        hw=np.nan,
                        B=0,
                        omitted=0,
                    ):
                        R = mse / ra
                        rows.append(
                            dict(
                                source=source,
                                db=db,
                                table=key,
                                n=n,
                                p=p,
                                d=d,
                                rho=rho,
                                b=b,
                                method=method,
                                protocol=protocol,
                                guarantee=guarantee,
                                effective=eff,
                                h=h,
                                recovery=(ra - mse) / (ra - re) if ra > re + 2e-14 else np.nan,
                                available_gain=ra - re,
                                **stats(p, mse, bias),
                                reps=B,
                                R_hw=hw,
                                lo=R - hw,
                                hi=R + hw,
                                wide=hw > 0.01,
                                omitted_mass=omitted,
                            )
                        )

                    rec("audit", ra, 0, True, eff=0)
                    rec("equal", re, vs[1], True, protocol="original_equal", h=vs[2])
                    rec("anonymous", g["mse"], g["bias"], d == 0, h=g["h"])
                    ids, m, om = mass[n, d, rho]
                    M, B, H = m @ arr[ids, j, i]
                    rec("thinning", M, B, True, eff=n * rate, h=H, omitted=om)
                    if rho:
                        for a in idx[key, n, d, rho].itertuples():
                            rec(
                                a.method,
                                a.R * ra,
                                a.bias,
                                False,
                                eff=n * rho if a.method == "label_only" else n,
                                hw=1.96 * a.R_se,
                                B=a.reps,
                            )
    df = save(f, "results", rows)
    g = df[df.method.isin(["thinning", "anonymous"]) & df.guarantee]

    def first(v):
        t = v[v.recovery >= 0.9]
        return t.rho.min()

    out = []
    for k, v in g.groupby(["source", "db", "table", "d", "n", "b"]):
        out.append(
            dict(
                zip(["source", "db", "table", "d", "n", "b"], k),
                first=first(v),
                thinning_first=first(v[v.method == "thinning"]),
                gain=v.available_gain.iloc[0],
                defined=v.recovery.notna().any(),
            )
        )
    save(f, "first", out)
    save(
        f,
        "summary",
        df.groupby(["source", "db", "d", "rho", "n", "b", "method"])[
            ["R", "bias", "abs_bias", "recovery", "wide", "effective"]
        ]
        .mean()
        .reset_index(),
    )
    N = len(sets) * len(ns) * len(c["b"]) * len(c["d"]) * len(c["rho"])
    return N, len(df.query("method=='audit'")), 0
