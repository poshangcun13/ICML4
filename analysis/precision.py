"""Verify clipped outputs, risk accuracy and the interrupted-run sensitivity."""

from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
from scipy.stats import binom

DEST = Path(__file__).resolve().parents[1] / "audit"
OUT = DEST.parent / "data/original"


def integral(n, lo=-0.5, hi=1.0):
    """Untruncated log gate, excluding b. No binomial CDF is required.

    Integrate derivative of (1+hi*t)^j (1+lo*t)^(n-j) from 0 to -1/lo.
    With F_j = n integral (1+hi*t)^j (1+lo*t)^(n-1-j) dt,
    F_0 = -1/lo and (-lo)(n-j) F_j = n + j hi F_(j-1).
    """
    a = np.empty(n)
    a[0] = -np.log(-lo)
    logn = np.log(n)
    for j in range(1, n):
        a[j] = np.logaddexp(logn, np.log(j * hi) + a[j - 1]) - np.log(-lo * (n - j))
    return a


def two_point_table(n, log_budget, lo=-0.5, hi=1.0, symmetric=False, loggate=None):
    if loggate is None:
        loggate = integral(n, lo, hi)
    if symmetric:
        np.testing.assert_allclose(1 - lo, hi)
        loggate = np.minimum(loggate, loggate[::-1])
    h = np.exp(np.minimum(0, loggate - log_budget))
    r = np.arange(n + 1) / n
    a = (1 - r) * np.r_[h, 0.0]
    c = r * np.r_[0.0, h]
    raw = lo * a + hi * c
    return np.array([raw, raw + 1 - a - c]).clip(0, 1)


def risk(p, q, table):
    pmf = binom.pmf(np.arange(table.shape[1]), table.shape[1] - 1, q)
    mean = np.array([1 - p, p]) @ table
    return (np.array([1 - p, p]) @ (table - p) ** 2 @ pmf, (mean - p) @ pmf)


def check_rational():
    """Verify raw tables and global pointwise clipping increments at n=1024.

    Check all x and counts with Python rational arithmetic, including b=1e-90.
    Unbiasedness before clipping follows from the leave-one-out identity.
    """
    n = 1024
    out = []
    for d in (9, 90):
        b = Fraction(1, 10**d)
        h = [2 * b]
        for j in range(1, n):
            h.append(2 * (n * b + j * h[-1]) / (n - j))
        h = [min(1, v) for v in h] + [0]
        table = two_point_table(n, d * np.log(10))
        diff = []
        for j in range(n + 1):
            r = Fraction(j, n)
            for x in (0, 1):
                s = x + (1 - x) * r * h[j - 1] - (1 - r) * (Fraction(1, 2) + x) * h[j]
                assert -b <= s <= 1 and 0 <= max(0, s) - s <= b
                diff.append(abs(table[x, j] - float(max(0, s))))
        out.append([n, d, len(diff), max(diff)])
    pd.DataFrame(out, columns="n digits cells max_abs_float_delta".split()).to_csv(
        DEST / "audit_rational.csv", index=False
    )
    return dict(
        rational_cells=sum(row[2] for row in out),
        max_abs_rational_coefficient_delta=max(row[-1] for row in out),
    )


def check_orha(panel):
    if not (DEST / "audit_strict_runs.csv").exists():
        return
    cleaned = pd.read_csv(DEST / "audit_strict_runs.csv").set_index(["id", "model"])
    subset = panel[panel.db == "O"].set_index(["id", "model"])
    rows = []
    for name in ("cos", "ridge"):
        rates = subset.xs(name, level="model").p.copy()
        for change in (False, True):
            if change:
                old = cleaned.xs(name, level="model")
                np.testing.assert_allclose(rates.loc[old.index], old.old_p, rtol=0, atol=1.0e-14)
                rates.update(old.clean_p)
            for d in (9, 90):
                table = two_point_table(1024, d * np.log(10))
                ratios = [risk(p, (1 + 2 * p) / 3, table)[0] / (p * (1 - p)) for p in rates]
                rows.append(
                    [
                        name,
                        change,
                        d,
                        len(rates),
                        rates.mean(),
                        np.mean(ratios),
                        min(ratios),
                        max(ratios),
                    ]
                )
    fields = "model complete_runs_only digits subjects mean_p mean_ratio min_ratio max_ratio"
    pd.DataFrame(rows, columns=fields.split()).to_csv(DEST / "audit_orha.csv", index=False)


def high(n, p, b):
    with mp.workdps(52):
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
        return float(M)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    print(check_rational())
    panel = pd.read_csv(OUT / "audit_panel.csv", float_precision="round_trip")
    check_orha(panel)
    results = pd.read_csv(OUT / "audit_risk.csv", float_precision="round_trip")
    assert len(results) == 122
    results["mse52"] = [high(1024, row.p, 10.0**-row.digits) for row in results.itertuples()]
    results["difference"] = abs(results.mse - results.mse52)
    results.to_csv(DEST / "precision.csv", index=False)
    print("Largest absolute MSE error", results.difference.max())
    assert results.difference.max() < 3e-15
