"""Numerical cross-check of the new results. Python 3.9+, numpy.
Use the archived cutoff values. This does not repeat the calibration search.
"""

import json
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

import numpy as np
from budget_tables import compare, rare, read


@lru_cache(None)
def counts(n, p):
    # Binomial mass from the mode, without factorials or a binomial library.
    q = (1 + 2 * p) / 3
    mode = int((n + 1) * q)
    w = np.zeros(n + 1)
    w[mode] = 1
    i = np.arange(mode, 0, -1)
    w[:mode] = np.cumprod(i / (n + 1 - i) * ((1 - q) / q))[::-1]
    i = np.arange(mode + 1, n + 1)
    w[mode + 1 :] = np.cumprod((n + 1 - i) / i * (q / (1 - q)))
    return w / w.sum()


def clipped(m):
    return np.maximum(3 * np.arange(m + 1) - m, 0) / (2 * m)


def gate(n, p, b):
    # A(j) = (2nb + 2j A(j-1))/(n-j) by the binomial count identity.
    # The uncapped recurrence is increasing. Stop on reaching the cap.
    a = np.ones(n)
    t = 0.0
    for j in range(n):
        t = (2 * n * b + 2 * j * t) / (n - j)
        if t >= 1:
            break
        a[j] = t
    w = counts(n, p)
    f = np.arange(n + 1) / n
    pos = f * np.r_[0, a]
    neg = (1 - f) * np.r_[a, 0]
    errors = [np.maximum(0, pos - neg / 2 + (1 - neg - pos) * x) - p for x in (0, 1)]
    terms = [float(m * (w @ (e * e))) for m, e in zip((1 - p, p), errors)]
    return (sum(terms), (1 - p) * (w @ errors[0]) + p * (w @ errors[1]), w @ (pos + neg), *terms)


def fold_risk(n, p, lengths, cuts):
    # Condition on X before taking any products. For a pair of folds
    # condition also on the count in their shared selection sample.
    D = len(lengths)
    total, bias = 0.0, 0.0
    for x, px in ((0, 1 - p), (1, p)):
        base = x - p
        ds, sq, tails = [], [], []
        for m, k in zip(lengths, cuts):
            w = counts(m, p)
            d = clipped(m) - x
            s = counts(n - m, p)[k:].sum()
            ds.append(s * (w @ d))
            sq.append(s * (w @ (d * d)))
            tails.append(np.r_[np.cumsum((w * d)[::-1])[::-1], 0.0])
        for i, j in combinations(range(D), 2):
            r = n - lengths[i] - lengths[j]
            u = np.arange(r + 1)
            first = tails[i][np.clip(cuts[j] - u, 0, lengths[i] + 1)]
            second = tails[j][np.clip(cuts[i] - u, 0, lengths[j] + 1)]
            sq.append(2 * (counts(r, p) @ (first * second)))
        total += px * (base**2 + 2 * base * sum(ds) / D + sum(sq) / (D * D))
        bias += px * (base + sum(ds) / D)
    return total, bias


def check():
    errors = defaultdict(float)
    recalc = defaultdict(dict)

    def check_field(d, field, est, series):
        diff = float(abs(float(d[field]) - est))
        assert np.isfinite(diff)
        errors[series + "_" + field] = max(errors[series + "_" + field], diff)

    rows = defaultdict(int)
    for group in ("E02", "E05"):
        for d in read(group):
            n, p, b = int(d["n"]), float(d["p"]), float(d["b"])
            method = d.get("method", "gate")
            if method == "oracle_upper":
                continue
            rows[group] += 1
            v = p * (1 - p)
            if method == "gate":
                mse, bias, h, u, z = gate(n, p, b)
                if group == "E02":
                    for key, value in [("h", h), ("x0", u), ("x1", z)]:
                        check_field(d, key, value, group)
            elif method in {"mix", "clip", "audit"}:
                c = clipped(n)
                B = counts(n, 0) @ c
                if method == "clip":
                    check_field(d, "bound", B, group)
                a = {"mix": min(1.0, b / B), "clip": 1.0, "audit": 0.0}[method]
                w = counts(n, p)
                mse = (1 - a) ** 2 * v + a * a * (w @ ((c - p) ** 2))
                bias = a * (w @ c - p)
            else:
                if method.startswith("split"):
                    lens = [n - round(n * float(method[5:]))]
                else:
                    k = int(method[-1])
                    lens = [n // k + int(i < n % k) for i in range(k)]
                mse, bias = fold_risk(n, p, lens, list(map(int, d["cut"].split("|"))))
            for key, value in [("mse", mse), ("R", mse / v), ("bias", bias)]:
                check_field(d, key, value, group)
            if group == "E05" and d["feasible"] == "True":
                recalc[n, p, b][method] = mse / v
    assert rows == {"E02": 260, "E05": 1125}
    assert errors["E05_R"] < 1e-11 and max(errors.values()) < 1e-9, errors
    result = defaultdict(lambda: [0, 0, 0])
    for (n, p, b), settings in recalc.items():
        diff = settings.pop("gate") - min(settings.values())
        result[b][0 if diff < -1e-10 else 2 if diff > 1e-10 else 1] += 1
    assert [result[b] for b in sorted(result)] == [
        [22, 1, 2],
        [21, 1, 3],
        [16, 3, 6],
        [11, 3, 11],
        [0, 3, 22],
    ]
    return dict(rows=rows, max_abs_difference=errors, outcomes=result)


def retention():
    import csv

    from budget_tables import ROOT

    with (ROOT / "data/E08/retained.csv").open() as f:
        rows = list(csv.DictReader(f))
    by_label = {}
    for rho in [0.25, 0.5]:
        subset = [r for r in rows if float(r["rho"]) == rho]
        assert len(subset) == len(set(r["table"] for r in subset)) == 71
        assert all(
            r["method"] == "thinning"
            and int(r["n"]) == 1024
            and float(r["b"]) == 1e-6
            and float(r["d"]) == 0.05
            for r in subset
        )
        expected = 1024 * rho * (1 - 1.5 * 0.05)
        assert all(abs(expected - float(r["effective"])) < 1e-10 for r in subset)
        fracs = [float(r["recovery"]) for r in subset]
        wins = sum(x >= 0.9 for x in fracs)
        assert wins == {0.25: 50, 0.5: 71}[rho]
        by_label[rho] = {
            "expected_retained": expected,
            "minimum_recovery": min(fracs),
            "recovered_90": wins,
        }
    assert round(by_label[0.5]["minimum_recovery"], 3) == 0.984
    return by_label


if __name__ == "__main__":
    print(
        json.dumps(
            dict(check=check(), baselines=compare(), rare=rare(), retention=retention()), indent=2
        )
    )
