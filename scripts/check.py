import numpy as np
import pandas as pd


def r(e, f="results"):
    return pd.read_csv(f"data/{e}/{f}.csv", float_precision="round_trip")


import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from scipy.special import ndtr
from scipy.stats import binom

os.chdir(Path(__file__).resolve().parents[1])
assert __debug__, "do not run this check with -O"
out = Path("audit")
out.mkdir(exist_ok=True)
cfg = json.loads(Path("data/grid.json").read_text())
assert (
    cfg["seed"] == 42 and cfg["seed_scope"] == ["E04", "E07", "E08"] and cfg["bootstrap"] == 10000
)
stats = {}


def record(key, **d):
    stats[key] = d
    print(key, d, flush=True)


def same(a, b, tol=2e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=True)


def index(d, cols):
    return d.set_index(cols, verify_integrity=True).sort_index()


def compare(a, b, cols):
    assert a.index.equals(b.index)
    same(a[cols], b[cols])


record(
    "randomization", base_seed=cfg["seed"], scope=cfg["seed_scope"], bootstrap_reps=cfg["bootstrap"]
)


@lru_cache(100)
def two(n, L):
    j = np.arange(n + 1)
    # Direct leave-one-out count formula. Reverse tails avoided at extreme tolerances.
    ell = np.logaddexp.accumulate(binom.logpmf(j[:-1], n, 1 / 3)) - binom.logpmf(
        j[:-1], n - 1, 1 / 3
    )
    h = np.exp(np.minimum(0, ell + np.log(3.0) - L))
    pos = j / n * np.r_[0, h]
    neg = (1 - j / n) * np.r_[h, 0]
    v = pos - 0.5 * neg
    return np.maximum(v, 0), np.maximum(1 - 1.5 * neg, 0), pos + neg, np.maximum(-v, 0)


def compute(n, p, L, q=None):
    p = np.atleast_1d(p)
    if q is None:
        q = (1 + 2 * p) / 3
    w = binom.pmf(np.arange(n + 1), n, np.atleast_1d(q)[:, None])
    w /= w.sum(axis=1, keepdims=True)
    a, c, h, neg = two(n, L)
    R = (w @ a**2 - 2 * p * (w @ a) + p * p) / p + (w @ c**2 - 2 * p * (w @ c) + p * p) / (1 - p)
    return R, (1 - p) * (w @ a) + p * (w @ c) - p, w @ h, (1 - p) * (w @ neg)


def witnesses(e):
    rec = pd.read_csv(out / (e + "_replay.csv"), float_precision="round_trip")
    k = ["file", "group", "round"]
    assert rec.verified.all()
    # Archived runs also carry the independently saved replay rows.
    if Path("data", e, "replay.csv").is_file():
        compare(index(rec, k), index(r(e, "replay"), k), ["lb", "ub", "gain_lo", "gain_hi"])
    d = r(e, "refined")
    z = rec.drop_duplicates(["file", "group"], keep="last").copy()
    z[["n", "p", "kind", "value"]] = z.file.str[:-5].str.split("_", expand=True)
    z = z.astype(dict(n=int, p=float, value=float))
    k = ["n", "p", "kind", "value", "group"]
    compare(index(z, k), index(d, k), ["lb", "ub", "gain_lo", "gain_hi"])
    same(d.ub - d.lb, d.width)
    assert (d.lb <= d.ub).all()
    for x in d.drop_duplicates(k[:-1]).itertuples():
        same(compute(x.n, x.p, x.L)[0][0], x.gate_R)
    exc = r(e, "excluded").reason.value_counts().to_dict()
    record(
        e,
        checks=len(rec),
        final=len(z),
        excluded=exc,
        tight=int((d.width <= 0.001).sum()),
        max_width=d.width.max(),
    )
    return d


a = witnesses("E01")
b = witnesses("E03")
k = ["n", "p", "kind", "value"]
d = index(b, k + ["group"]).unstack("group")
sep = d.lb.D - d.ub.B
assert (
    d.lb.to_numpy()[:, :, None]
    <= d.ub.to_numpy()[:, None, :] + np.tril(np.ones((7, 7)), -1)[None, :, :] * 3 + 1e-12
).all()
shared = index(a, k).index.intersection(d.index)
for field in ("lb", "ub"):
    same(index(a, k).loc[shared, field], d[field].D.loc[shared])
record(
    "nested",
    groups=len(d),
    strict=int((sep > 0).sum()),
    margin=int((sep > 1e-10).sum()),
    shared=len(shared),
)
d["separation", "margin"] = sep
d.to_csv(out / "nested.csv")
x = a.query("n==64 & p==.25 & kind=='b' & b==.001").iloc[0]
record("anchor", **x[["gate_R", "lb", "ub", "gain_lo", "gain_hi"]].to_dict())
assert 0.27116 <= x.lb <= x.ub <= 0.27147 and 0.0937 <= x.gain_lo <= x.gain_hi <= 0.0948
u = r("E02")
same(u.p, np.where(u["mode"] == "moving", u.value / np.sqrt(u.n), u.value))
same(u.b, np.where(u.kind == "bp", u.level * u.p, u.level))
for x in u.itertuples():
    same(np.array(compute(x.n, x.p, -np.log(x.b)))[:2, 0], [x.R, x.bias])
h = r("E02", "first")
for x in h.itertuples():
    y = u[
        (u["mode"] == x.mode)
        & (u.value == x.value)
        & (u.kind == x.kind)
        & (u.level == x.level)
        & (u.R < x.r)
    ]
    same(y.n.min(), x.first_n)
    assert x.reached == bool(len(y))
record("E02", cases=len(u), above_one=int((u.R > 1).sum()), unreached=int((~h.reached).sum()))
t = r("E04")
laws = r("E04", "laws")
e = t.merge(laws, on="law")
g = e[(e.s > 0) & e.main]
same(g.z, (g.L - g.n * g.K) / (g.s * np.sqrt(g.n)))
same(g.Phi, ndtr(g.z))
same(t.mse, 0.1875 * t.R)
same(t.lo, t.R - 1.96 * t.se)
same(t.hi, t.R + 1.96 * t.se)
mx = g.assign(dev=(g.R - g.Phi).abs()).groupby(["law", "n"]).dev.max()
same(mx, index(r("E04", "crossings"), ["law", "n"]).loc[mx.index, "max_deviation"])
record(
    "E04",
    rows=len(t),
    laws=len(laws),
    wide=int(t.wide.sum()),
    mc_limits=[int(g.reps.min()), int(g.reps.max())],
    quad_max=t.exact_subset_diff.max(),
    eps3_max=mx["eps3", 1024],
)
m = r("E05")
for x in m[m.method == "gate"].itertuples():
    same(compute(x.n, x.p, -np.log(x.b))[0][0], x.R)
same(m.R, m.mse / (m.p * (1 - m.p)))
k = ["n", "p", "b"]
v = m[m.method != "oracle_upper"]
assert (v.feasible == (v.bound <= v.b + 1e-12)).all()
vs = v[v.feasible]
best = vs.groupby(k).R.min()
w = index(r("E05", "winners").query("set=='valid'"), k)
same(best, w.R)
tied = vs.join(best.rename("top"), on=k)
tied = tied[abs(tied.R - tied.top) < 1e-10]
o = index(r("E05", "oracle_reference"), k)
same(o.ub, index(m[m.method == "oracle_upper"], k).R)
same(o[["lb", "ub"]], index(a[a.kind == "b"], k).loc[o.index, ["lb", "ub"]])
record(
    "E05",
    settings=len(best),
    infeasible_clip=int((~v.feasible).sum()),
    first_min=w.method.value_counts().to_dict(),
    ties=int((tied.groupby(k).size() > 1).sum()),
    shared_min=tied.method.value_counts().to_dict(),
    oracle=len(o),
)
# Independently reconstruct baseline error rates from the original decoder counts.
tasks = r("E07", "tasks")
pop = index(tasks[tasks.validated_against_panel], ["person"])
orig = []
for dataset, prefix in [("audit_panel", "main_"), ("audit_heldout", "extra_")]:
    f = r("original", dataset)
    orig.append(f[f.model == "cos"].assign(person=prefix + f.id))
compare(index(pd.concat(orig), ["person"]), pop, ["n00", "n01", "n10", "n11", "p"])
same(pop.n11 / pop.pairs, pop.p)
z = r("E07")
same(z.R - z.iid_R, z.delta_R)
k = ["panel", "protocol", "n", "b"]
rows = []
assert (
    (z.status == "short_population")
    == (z.protocol.isin(["segment", "without"]) & (z.n > z.population))
).all()
for key, g in z[z.status == "ok"].groupby(k):
    g = g.sort_values("person")
    assert g.person.is_unique and (g.status == "ok").all()
    rng = np.random.default_rng(
        [
            cfg["seed"],
            *np.frombuffer(
                hashlib.sha256(str((7, key[0], tuple(g.person))).encode()).digest()[:16],
                dtype="<u4",
            ),
        ]
    )
    ix = rng.integers(len(g), size=(cfg["bootstrap"], len(g)))
    row = dict(zip(k, key), people=len(g), iid_R=g.iid_R.mean())
    same(compute(key[2], g.p.to_numpy(), -np.log(key[3]))[0], g.iid_R)
    for col in [
        "R",
        "bias",
        "abs_bias",
        "h",
        "delta_R",
        "delta_bias",
        "lag1_joint",
        "variance_factor",
    ]:
        y = g[col].to_numpy()
        row[col] = y.mean()
        row[col + "_lo"], row[col + "_hi"] = np.quantile(y[ix].mean(axis=1), [0.025, 0.975])
    rows.append(row)
boot = pd.DataFrame(rows)
boot.to_csv(out / "bootstrap.csv", index=False)
t = index(r("E07", "summary"), k)
compare(index(boot, k), t, list(t.columns))
j = z.query("protocol=='block' & n==1024 & b==1e-9 & panel!='T_test'")
assert len(j) == 71 and (j.abs_bias > j.b + 2e-11).all() and (j.delta_R > 0).all()
record(
    "E07",
    primary=len(pop),
    bootstrap_rows=len(boot),
    all_positive=len(j),
    min_bias=j.abs_bias.min(),
)
u = r("E09")
e = r("E09", "endpoints")
for a in ["low", "high"]:
    cells = e[[a + x for x in ("00", "01", "10", "11")]].to_numpy()
    same(cells.sum(axis=1), np.ones(len(e)))
    assert cells.min() >= -1e-14
    same(cells[:, 3], e["p" + a])
    same(
        cells[:, 3] + (1 / 3 + e.d) * cells[:, 2] + (1 / 3 - e.d / 2) * (cells[:, 0] + cells[:, 1]),
        e.q,
    )


def qbounds(d, q):
    w1, w2 = 1 / 3 + d, 1 / 3 - d / 2
    wlo, whi = np.minimum(w1, w2), np.maximum(w1, w2)
    return np.maximum(0, (q - whi) / (1 - whi)), np.minimum(1, (q - wlo) / (1 - wlo))


pl, ph = qbounds(e.d, e.q)
same(e.plow, pl)
same(e.phigh, ph)
same(e.D, ph - pl)
lo, hi = qbounds(u.d, u.q)
same(hi - lo, u.D)
same(u.delta, 1.5 * u.q - 0.5 - u.p)
same(u.delta * u.h + u.eps, u.bias)
assert (u.eps >= -2e-11).all() and (u.eps <= u.b + 2e-11).all()
same(u.abs_over_b, u.abs_bias / u.b, 1e-7)
assert (u.violation == (u.abs_bias > u.b + 2e-11)).all()
assert u[u.D == 0].lower.isna().all()
x = u[u.D > 0]
same(np.maximum(1 - 2 * x.b / x.D, 0) ** 2, x.lower)
m = u[u.source == "EEG"].join(pop, on="table", rsuffix="_table")
same(m.p, m.p_table)
same(m.q, m.p + ((1 / 3 + m.d) * m.n10 + (1 / 3 - m.d / 2) * (m.n00 + m.n01)) / m.pairs)
for (n, b), g in m[(m.n == 1024) & (m.b.isin([1e-6, 1e-9]))].groupby(["n", "b"]):
    same(
        np.stack(compute(n, g.p.to_numpy(), -np.log(b), g.q.to_numpy()), axis=1),
        g[["R", "bias", "h", "eps"]],
    )
m = m[(m.n == 1024) & (m.b == 1e-9) & (m.d == 0.001)]
assert len(m) == 71 and m.violation.all() and m.lower.min() > 0.999997
record(
    "E09",
    rows=len(u),
    pairs=len(e),
    violations=int(m.violation.sum()),
    min_factor=m.abs_over_b.min(),
    min_floor=m.lower.min(),
    mean_R=m.R.mean(),
    mean_abs_bias=m.abs_bias.mean(),
    max_residual=u.residual.abs().max(),
)
t = r("E08")
k = ["table", "d", "n", "b", "rho"]
y = index(t[t.method == "thinning"], k)
eq = index(t[t.method == "equal"], k)
assert y.index.equals(eq.index) and ((1 - eq.R) * eq.p * (1 - eq.p) > 2e-14).all()
same(y.available_gain, (1 - eq.R) * eq.p * (1 - eq.p))
same(y.recovery, (1 - y.R) / (1 - eq.R), 1e-8)
y = y.reset_index()
same(y.effective, y.n * 3 * y.rho * np.minimum(1 / 3 + y.d, 1 / 3 - y.d / 2))
assert y.guarantee.all() and (y.abs_bias <= y.b + 2e-11).all()
first = index(r("E08", "first"), k[:-1])
z = y[y.recovery >= 0.9].groupby(k[:-1]).rho.min().reindex(first.index)
same(first.thinning_first, z)
z0 = first.reset_index().query("source=='EEG' & d==.05 & b==1e-6 & n==1024")
m = y.query("source=='EEG' & d==.05 & b==1e-6 & n==1024")
# Independent sum over every possible retained sample size with no mass truncation.
pv = pop.p.to_numpy()
risks = [np.ones(len(pop))]
for j in range(1, 1025):
    risks.append(compute(j, pv, -np.log(1e-6))[0])
err = []
for rho, g in m.groupby("rho"):
    g = g.set_index("table").loc[pop.index]
    w = binom.pmf(np.arange(1025), 1024, 3 * rho * (1 / 3 - 0.05 / 2))
    rec = w @ np.asarray(risks)
    same(rec, g.R)
    err.append(abs(g.R - rec).max())
mc = r("E08", "paired_mc")
wide = mc[1.96 * mc.R_se > 0.01]
assert (wide.reps == 65536).all()
same(mc.rate, mc.rho * 3 * np.minimum(1 / 3 + mc.d, 1 / 3 - mc.d / 2))
ix = mc.rate_se > 0
same(mc.z_rate[ix], ((mc.obs_rate - mc.rate) / mc.rate_se)[ix], 1e-8)
same(mc.obs_rate[~ix], mc.rate[~ix])
record(
    "E08",
    rows=len(t),
    tested=len(m),
    minimum_half=m[m.rho == 0.5].recovery.min(),
    medians=z0.groupby("db").thinning_first.median().to_dict(),
    quarter_pass=int((m[m.rho == 0.25].recovery >= 0.9).sum()),
    misses=first[first.thinning_first.isna()].source.value_counts().to_dict(),
    denom_min=eq.available_gain.min(),
    max_recalc=max(err),
    tail=y.omitted_mass.max(),
    mc=len(mc),
    wide=len(wide),
    max_z=mc.z_rate.abs().max(),
)
# Legacy binary figure and original two-tolerance comparison.
v = r("original", "curves")
same(v.limit, ndtr(v.z))
for n, g in v.groupby("n"):
    for x in g.iloc[:: max(1, len(g) // 10)].itertuples():
        same(compute(n, x.p, x.L)[0][0], x.ratio, 1e-8)
w = r("original", "scaling")
same(w.width_ratio, w.width / w.pred_width)
p0 = pop[pop.index.str.startswith("main_")]
assert len(p0) == 61
a, b = [compute(1024, p0.p.to_numpy(), -np.log(v))[0] for v in [1e-9, 1e-90]]
s = pd.DataFrame(dict(db=p0.db, r9=a, r90=b)).groupby("db").mean()
same(s, r("original", "panel_check").set_index("db").loc[s.index, ["r9", "r90"]])
record(
    "legacy",
    n=len(p0),
    r9=a.mean(),
    r90=b.mean(),
    width_ratio=w.set_index("n").width_ratio.loc[[128, 65536]].to_dict(),
)
(out / "checks.json").write_text(json.dumps(stats, indent=2, default=float))
