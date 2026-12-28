"""Visual comparison populations, sampling protocols and participant bootstrap (E07)."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import binom, hypergeom

from src.base import ROOT, G, exact, gate, measure, panel, pm, qs, rng, save

CH = "P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2".split()


def extra(sub):
    import mne

    files = sorted(
        p
        for p in sub.rglob("*events.tsv")
        if any(f"ses-0{i}_task-images_run-0{j}_" in p.name for i in (1, 3) for j in (5, 6))
    )
    assert len(files) == 4
    ban = set()
    tables = []
    for name in files:
        d = pd.read_csv(name, sep="\t").query("trial_type=='stim_train'").copy()
        d["value"] = d.value.astype(int)
        if "run-05" in name.name:
            ban.update(d.value)
        else:
            tables.append((name, d.drop_duplicates("value").set_index("value")))
    labels = sorted(set(tables[0][1].index) & set(tables[1][1].index) - ban)
    features = []
    ix = []
    for h, (name, d) in enumerate(tables):
        assert f"ses-0{1 + 2 * h}" in name.name
        starts = d.loc[labels, "sample"].to_numpy(int)
        with mne.io.read_raw_edf(
            name.with_name(name.name.replace("events.tsv", "eeg.edf")), verbose="ERROR"
        ) as raw:
            assert raw.info["sfreq"] == 256
            x = raw.get_data(picks=[raw.ch_names.index(c) for c in CH])
            v = x.T[starts[:, None] + np.arange(46)] * 1e6
            v -= np.median(v, axis=2, keepdims=True)
            edges = np.rint(np.arange(10) * 0.02 * 256).astype(int)
            y = np.stack([v[:, i:j].mean(1) for i, j in zip(edges, edges[1:])], axis=2)
            features.append(y - y[:, :, :2].mean(2, keepdims=True))
            ix.extend([[h, l, t] for l, t in zip(labels, starts)])
    return np.vstack(features), np.asarray(ix)


def cross(path):
    a = np.load(path)
    v = a["x"][:, :, :, :, 5:14].reshape(-1, 17, 9).astype(float)
    assert a["x"].shape[:3] == (2, 200, 16) and list(a["channels"]) == CH
    assert np.all(a["r"][0] == 1) and np.all(a["r"][1] == 2)
    return v, np.c_[
        np.repeat([0, 1], 3200), np.tile(np.repeat(np.arange(200), 16), 2), a["i"].ravel()
    ]


def norm(x):
    return x / np.maximum(1e-10, np.linalg.norm(x, axis=1, keepdims=True))


def decode(v, ix, db, session):
    assert v.shape == (len(ix), 17, 9) and np.isfinite(v).all()
    train = ix[:, 0] == 0
    lab, y = np.unique(ix[:, 1], return_inverse=True)
    assert set(y[train]) == set(y[~train]) == set(range(len(lab)))
    if not session:
        assert set(ix[train, 2]).isdisjoint(ix[~train, 2])
    gap = (
        min(np.diff(np.sort(ix[:, 2])))
        if not session
        else min(np.diff(np.sort(ix[train, 2])).min(), np.diff(np.sort(ix[~train, 2])).min())
    )
    assert gap >= (46 if db == "A" else 180)
    ids = np.argsort(ix[~train, 2])
    q = y[~train][ids]
    other = np.arange(len(lab))[None, :]
    H = np.eye(len(lab))[y[train]]
    codes = 0
    for cols in [[0, 2, 9, 10, 14], [8, 6, 13, 12, 16]]:
        x = v[:, cols].reshape(len(v), -1)
        z = norm(x - x[train].mean(0))
        s = z[~train][ids] @ norm(H.T @ z[train]).T
        d = s - s[np.arange(len(q)), q, None]
        codes = 2 * codes + ((d > 0) | ((d == 0) & (other < q[:, None])))[
            other != q[:, None]
        ].reshape(len(q), -1).astype(int)
    return codes, gap


@lru_cache(3)
def channel(n):
    i = np.arange(n + 1)
    P = binom.pmf(i[None, :] - i[:, None], n - i[:, None], 1 / 3)
    assert np.max(abs(P.sum(1) - 1)) < 1e-11
    return P


def protocol(y, n, kind):
    z = y.ravel()
    N = z.size
    p = z.mean()
    w = y.shape[1]
    if kind == "iid":
        return pm(n, qs(p)), 0.0
    if kind == "without":
        if N < n:
            return None, np.nan
        # exact integer-draw population pmf via normalised log combinatorial weights
        d = hypergeom.pmf(np.arange(n + 1), N, z.sum(), n)
        corr = -1 / (N - 1)
    if kind == "segment":
        if N < n:
            return None, np.nan
        cum = np.r_[0, np.cumsum(np.r_[z, z[: n - 1]])]
        d = np.bincount(cum[n:] - cum[:-n], minlength=n + 1) / N
        corr = ((z * np.roll(z, -1)).mean() - p * p) / (p * (1 - p))
    if kind == "block":
        # Independent uniformly chosen queries, random distractor order inside each block.
        a = y.sum(1)
        u = np.bincount(a, minlength=w + 1) / len(y)
        m, l = divmod(n, w)
        d = np.array([1.0])
        for _ in range(m):
            d = np.convolve(d, u)
        if l:
            q = np.arange(w + 1)
            d = np.convolve(d, u @ hypergeom.pmf(np.arange(l + 1)[None, :], w, q[:, None], l))
        pair = (a * (a - 1)).mean() / (w * (w - 1))
        corr = (pair - p * p) / (p * (1 - p)) * (n - m - int(l > 0)) / (n - 1)
    assert abs(d.sum() - 1) < 5e-9, (d.sum(), N, n)
    w = d @ channel(n)
    w /= sum(w)
    assert abs(w @ np.arange(n + 1) / n - qs(p)) < 5e-10
    return w, corr


def run(f, sm, raw):
    c = G["E07"]
    ref = panel()
    ids = {(db, tuple(row)): alias for alias, db, row in ref}
    assert len(ids) == 71
    files = sorted((ROOT / "work/window").glob("*.npz"))
    extra_dirs = [(raw / "Alljoined_NEMAR_v1.0.2") / f"sub-{i}" for i in range(11, 21)]
    assert len(list((ROOT / "work/session").glob("T*.npz"))) == 10
    assert len(files) == 61 and len(extra_dirs) == 10, (
        "missing x[N,17,9], ix[N,3] or EDF/events for extra sessions"
    )
    jobs = (
        [(path, path.name[0], "original") for path in files]
        + [(path, "A", "extra") for path in extra_dirs]
        + [(path, "T", "session_test") for path in sorted((ROOT / "work/session").glob("T*.npz"))]
    )
    if sm:
        jobs = [jobs[i] for i in [0, 10, 51, 61, 71]]
    rows = []
    protocols = []
    alias = {}
    for path, db, mode in jobs:
        if mode == "original":
            data = np.load(path)
            x, ix = data["x"], data["ix"]
            log = json.loads(str(data["log"]))
            if db == "A":
                assert "ses-01" in log[0][0] and "ses-03" in log[1][0]
        elif mode == "extra":
            x, ix = extra(path)
        else:
            x, ix = cross(path)
        split = (
            {"T": "presentations", "A": "session_01_03", "O": "runs_1_4_vs_5_8"}[db]
            if mode != "session_test"
            else "test_session_01_02"
        )
        cell, gap = decode(x, ix, db, db == "A" or mode == "session_test")
        counts = np.bincount(cell.ravel(), minlength=4)
        if mode != "session_test":
            name = ids[(db, tuple(counts))]
            alias[path.stem] = name
        else:
            name = alias.get(path.stem, "test_only")
        p = counts[-1] / counts.sum()
        label = db + "_" + ("primary" if mode != "session_test" else "test")
        protocols.append(
            dict(
                person=name,
                db=db,
                panel=label,
                split=split,
                source=mode,
                train=sum(ix[:, 0] == 0),
                queries=cell.shape[0],
                distractors=cell.shape[1],
                pairs=cell.size,
                min_gap_samples=gap,
                validated_against_panel=mode != "session_test",
                n00=counts[0],
                n01=counts[1],
                n10=counts[2],
                n11=counts[3],
                p=p,
            )
        )
        for n in c["n"]:
            for kind in c["protocol"]:
                w, corr = protocol((cell == 3).astype(np.int64), n, kind)
                for b in c["b"]:
                    head = dict(
                        person=name,
                        db=db,
                        panel=label,
                        split=split,
                        p=p,
                        n=n,
                        b=b,
                        protocol=kind,
                        population=cell.size,
                    )
                    if w is None:
                        rows.append(dict(**head, status="short_population"))
                        continue
                    t, h = gate(n, -np.log(b))
                    y = measure(p, t, w, h)
                    matched = exact(p, n, -np.log(b))
                    rows.append(
                        dict(
                            **head,
                            status="ok",
                            lag1_joint=corr,
                            lag1_report=corr * 4 * p * (1 - p) / (9 * qs(p) * (1 - qs(p))),
                            mass_err=abs(w.sum() - 1),
                            **y,
                            iid_R=matched["R"],
                            delta_R=y["R"] - matched["R"],
                            delta_bias=y["bias"] - matched["bias"],
                            variance_factor=(w @ (np.arange(n + 1) - n * qs(p)) ** 2)
                            / (n * qs(p) * (1 - qs(p))),
                        )
                    )
        print(label, len(protocols))
    df = save(f, "results", rows)
    save(f, "tasks", protocols)
    a = []
    for key, d in df.query("status=='ok'").groupby(["panel", "protocol", "n", "b"]):
        assert d.person.nunique() == len(d)
        # Identical people get the same resampling indices in each paired method.
        d = d.sort_values("person")
        idx = rng(7, key[0], tuple(d.person)).integers(len(d), size=(G["bootstrap"], len(d)))
        row = dict(zip(["panel", "protocol", "n", "b"], key), people=len(d))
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
            y = d[col].values
            row[col] = y.mean()
            row[col + "_lo"], row[col + "_hi"] = (
                np.quantile(y[idx].mean(1), [0.025, 0.975]) if len(y) > 1 else (np.nan, np.nan)
            )
        a.append(row)
    save(f, "summary", a)
    save(
        f,
        "session_support",
        [
            dict(db="A", available="yes", source="sessions 01 and 03"),
            dict(db="T", available="yes", source="different test task cached sessions 01 and 02"),
            dict(db="O", available="no", source="single session; only runs available"),
        ],
    )
    return len(rows), sum(df.status == "ok"), sum(df.status != "ok")
