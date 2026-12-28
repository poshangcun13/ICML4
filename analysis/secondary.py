"""Recompute auxiliary tables and split controls from derived counts."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest
from strengthen import OUT, save, test_power, values, weights


@lru_cache(None)
def split_ok(m, c, b):
    # Opposite monotonicities. At each node test left endpoint and upper bound.
    rem = 1024 - m
    grid = np.linspace(1 / 3, 1, 257)
    low, high = grid[:-1], grid[1:]
    i = (rem - 1) // 3
    for _ in range(40):
        change = 0.5 * binom.cdf(i, rem, low) - 1.5 * low * binom.cdf(i - 1, rem - 1, low)
        if np.any(binom.sf(c - 1, m, low) * change > b):
            return False
        bad = binom.sf(c - 1, m, high) * change > b
        if not np.any(bad):
            return True
        lo, hi = low[bad], high[bad]
        mid = (lo + hi) / 2
        low, high = np.r_[lo, mid], np.r_[mid, hi]
    raise ValueError("Split calibration did not converge")


def panel():
    a = pd.read_csv(OUT / "audit_panel.csv").query("model=='cos'")
    t = pd.read_csv(OUT / "audit_heldout.csv").query("model=='cos'").copy()
    t["db"] = "New"
    rows = []
    splits = []
    bts = []
    for d, cut in [(9, [130, 247, 390]), (90, [252, 465, 725])]:
        b = 10.0**-d
        T = values(1024, -np.log(b))[0]
        for r in pd.concat([a, t], ignore_index=True).itertuples():
            p = r.n11 / (r.n00 + r.n01 + r.n10 + r.n11)
            assert abs(r.p - p) < 1e-13
            q = (1 + 2 * p) / 3
            mse = (weights(1024, p) * (T - p) ** 2).sum()
            m = test_power(1024, b, p)[2]
            lower = (1 - p) * max(0, p - m) ** 2 + max(0, (1 - p) * (p - m) - b) ** 2 / p
            rows.append(
                dict(
                    id=r.id,
                    db=r.db,
                    digits=d,
                    p=p,
                    mse=mse,
                    ratio=mse / (p * (1 - p)),
                    lower_ratio=lower / (p * (1 - p)),
                )
            )
            if r.db == "New":
                continue
            splits_row = dict(id=r.id, db=r.db, digits=d)
            for size, c in zip([256, 512, 768], cut):
                assert split_ok(size, c, b) and not split_ok(size, c - 1, b)
                l = 1024 - size
                j = np.arange(l + 1)
                pr = binom.sf(c - 1, size, q)
                cond = binom.pmf(j, l, q) @ ((1.5 * j / l - 0.5).clip(0, 1) - p) ** 2
                splits_row["split" + str(size)] = (1 - pr) * p * (1 - p) + pr * cond
            splits_row["best"] = min(splits_row["split" + str(m)] for m in [256, 512, 768])
            splits.append(splits_row)
    allrows = save("risks_check", rows)
    allrows.query("db!='New'").to_csv(OUT / "audit_risk.csv", index=False)
    by = allrows.pivot(index=["db", "id"], columns="digits", values="ratio").reset_index()
    for lab, t in by.groupby("db"):
        seed = 85902 if lab == "New" else 85801 + "TAO".index(lab)
        ix = np.random.default_rng(seed).integers(0, len(t), (20000, len(t)))
        s = dict(db=lab, n=len(t), seed=seed)
        for digits in (9, 90):
            x = t[digits].to_numpy()
            s[f"r{digits}"] = x.mean()
            s[f"lo{digits}"], s[f"hi{digits}"] = np.quantile(x[ix].mean(1), [0.025, 0.975])
        if lab != "New":
            above = t[90] - t[9] - 0.8
            s["raw"] = binomtest(
                sum(above > 1e-12), sum(abs(above) > 1e-12), 0.5, alternative="greater"
            ).pvalue
        bts.append(s)
    ci = pd.DataFrame(bts).sort_values("raw")
    ci["holm"] = np.minimum(1, np.maximum.accumulate(ci.raw.to_numpy() * [3, 2, 1, 0]))
    print(save("panel_check", ci).to_string(index=False))
    print(save("split_check", splits).groupby(["digits", "db"]).best.mean())


def classification_errors():
    from sklearn.datasets import load_digits, load_wine
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    seed = 1707
    for task, loader in [("digits", load_digits), ("wine", load_wine)]:
        x, y = loader(return_X_y=True)
        split = StratifiedShuffleSplit(n_splits=1, train_size=0.6, random_state=seed)
        train, test = next(split.split(x, y))
        scaler = StandardScaler().fit(x[train])
        assert not set(train) & set(test)
        estimators = [
            LogisticRegression(max_iter=3000, random_state=seed),
            KNeighborsClassifier(n_neighbors=1),
            DecisionTreeClassifier(max_depth=3, random_state=seed),
        ]
        errors = []
        for clf in estimators:
            pred = clf.fit(scaler.transform(x[train]), y[train]).predict(scaler.transform(x[test]))
            errors.append(int(np.sum(pred != y[test])))
        yield task, len(test), errors


def two_sided():
    out = []
    for task, total, errs in classification_errors():
        for clf, e in zip(["log", "NN", "tree"], errs):
            p = e / total
            for n in [128, 1024, 8192]:
                f = 0.2
                g = 1 - 2 * f
                q = f + g * p
                j = np.arange(n)
                logh = (
                    np.log(1e-9 * g / (f * (1 - f)))
                    + np.logaddexp.accumulate(binom.logpmf(j, n, f))
                    - binom.logpmf(j, n - 1, f)
                )
                a = np.exp(np.minimum(0, np.minimum(logh, logh[::-1])))
                r = np.arange(n + 1) / n
                X = np.arange(2)[:, None]
                rule = (
                    X + ((1 - f) / g - X) * r * np.r_[0, a] + (-f / g - X) * (1 - r) * np.r_[a, 0]
                ).clip(0, 1)
                mse = (weights(n, p, q) * (rule - p) ** 2).sum()
                out.append(
                    dict(task=task, model=clf, errors=e, n=n, mse=mse, ratio=mse / (p * (1 - p)))
                )
    print(save("two_sided_check", out).pivot(index=["task", "model"], columns="n", values="ratio"))


if __name__ == "__main__":
    panel()
    two_sided()
