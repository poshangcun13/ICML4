"""Shared count laws, risk evaluation, numerical integration and seeded streams."""

import hashlib
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE
import numpy as np
import pandas as pd
from scipy.special import roots_legendre
from scipy.stats import binom

G = json.loads((BASE / "configs/grid.json").read_text())
prod = itertools.product


def save(folder, name, data):
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    f = folder / (name + ".csv")
    tmp = f.with_suffix(".part")
    df.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(f)
    return df


def rng(*key):
    return np.random.default_rng(
        [G["seed"], *np.frombuffer(hashlib.sha256(str(key).encode()).digest()[:16], dtype="<u4")]
    )


def qs(p):
    return (1 + 2 * p) / 3


def info(p):
    q = qs(p)
    if p == 1:
        return math.log(3), 0.0
    return float(q * np.log(3 * q) + (1 - q) * np.log(1.5 * (1 - q))), float(
        np.sqrt(q * (1 - q)) * np.log(2 * q / (1 - q))
    )


def pm(n, q):
    a = binom.pmf(np.arange(n + 1), n, q)
    err = abs(a.sum() - 1)
    assert err < 2e-9, (n, q, err)
    return a / a.sum()


@lru_cache(80)
def logs(n):
    j = np.arange(n)
    return (
        np.log(3)
        + np.logaddexp.accumulate(binom.logpmf(j, n, 1 / 3))
        - binom.logpmf(j, n - 1, 1 / 3)
    )


@lru_cache(150)
def gate(n, L):
    if n == 0:
        return np.array([[0.0], [1.0]]), np.zeros(1)
    a = np.exp(np.minimum(logs(n) - L, 0))
    x = np.arange(n + 1) / n
    h0 = np.r_[a, 0.0] * (1 - x)
    h1 = np.r_[0.0, a] * x
    h = h0 + h1
    c = h1 - 0.5 * h0
    c[:-1][a < 1] = 0  # exact raw value = -b where the zero-report gate is uncapped
    t = np.clip(np.array([c, 1 - 1.5 * h0]), 0, 1)
    return t, h


def stats(p, m, b):
    return dict(mse=m, R=m / (p * (1 - p)) if 0 < p < 1 else np.nan, bias=b, abs_bias=abs(b))


def measure(p, t, w, h=None):
    err = t - p
    u = (err**2) @ w * np.array([1 - p, p])
    b = np.array([1 - p, p]) @ (err @ w)
    return dict(**stats(p, u.sum(), b), x0=u[0], x1=u[1], h=h @ w if h is not None else np.nan)


def exact(p, n, L, q=None):
    t, h = gate(n, L)
    return measure(p, t, pm(n, qs(p) if q is None else q), h)


def integrate(z, m, counts=None):
    # no endpoint nodes; log normalise before dividing out each factor
    x, w = roots_legendre(m)
    a = 1 + (1 + x[None, :, None]) * z[:, None, :]
    ell = np.log(a)
    full = (ell.sum(-1) if counts is None else (ell * counts[:, None, :]).sum(-1)) + np.log(w)
    scale = full.max(1)
    I = np.einsum("bi,bij->bj", np.exp(full - scale[:, None]), 1 / a, optimize=False)
    return np.log(I) + scale[:, None] + np.log(z.shape[1] if counts is None else counts[0].sum())


def general(z, L):
    if np.isinf(L):
        return np.repeat([[0.0, 1.0]], len(z), axis=0)
    h = np.exp(np.minimum(0, integrate(z, (z.shape[1] + 1) // 2) - L))
    a = (h * z).mean(1)
    return np.column_stack((np.maximum(0, a), np.maximum(0, a + 1 - h.mean(1))))


def panel():
    rows = []
    for cohort, file in [("main", "audit_panel"), ("extra", "audit_heldout")]:
        df = pd.read_csv(ROOT / "data/original" / (file + ".csv")).query("model=='cos'")
        for t in df.itertuples():
            c = np.array([t.n00, t.n01, t.n10, t.n11])
            assert abs(t.p - c[-1] / sum(c)) < 1e-12
            rows.append((cohort + "_" + t.id, getattr(t, "db", "A"), c))
    assert len(rows) == 71
    return rows


def tables(sm):
    rows = [("EEG", db, i, c / sum(c)) for i, db, c in panel()]
    if sm:
        rows = [rows[0]]
    for p in G["E08"]["synthetic"]:
        for key, c in [("equal", [1 / 3] * 3), ("one", [1, 0, 0]), ("asym", [0.6, 0.3, 0.1])]:
            for j in range(1 if key == "equal" else 3):
                rows.append(
                    ("synthetic", "sim", f"{p}_{key}{j}", np.r_[(1 - p) * np.roll(c, j), p])
                )
    return rows


def rvec(c):
    return c[[2, 1, 0]] + c[3]


def weights(d):
    return np.array([1 / 3 + d, 1 / 3 - d / 2, 1 / 3 - d / 2])


def testgrid(a, sm):
    return a[:1] if sm else a
