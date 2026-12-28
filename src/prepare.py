"""Convert the specified raw recordings to the fixed trial populations."""

import collections
import csv
import json
import re

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from src.eeg import CH, extra, norm
from src.sources import BASE, DIR

CHANNELS = CH
BRANCHES = ("P7 P3 PO7 PO3 O1", "P8 P4 PO8 PO4 O2")
ROOT = BASE / "raw"
CACHE = BASE / "work/session"


def paths(d, s):
    p = ROOT / DIR[d] / f"sub-{s:02d}"
    pat = {"T": "*task-test_events.tsv", "A": "*events.tsv", "O": "*events.tsv"}[d]
    return sorted(p.rglob(pat))


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def cells(d, p):
    run = 0
    for r in rows(p):
        if d == "T":
            if r["trial_type"] != "image":
                continue
            y = int(r["tot_img_number"]) - 1
            run = int(re.search(r"ses-(\d+)", p.name)[1])
        if d == "O":
            m = re.fullmatch(r"Stimulus/S\s*(\d+)", r["trial_type"])
            if m is None:
                continue
            i = int(m[1])
            if 101 <= i <= 108:
                run = i - 100
            if not 1 <= i <= 64:
                continue
            y = i - 1
        yield run, y, int(r["sample"])


def selected_events(id):
    d, s = id[0], int(id[1:])
    sub = ROOT / DIR[d] / f"sub-{s:02d}"
    if d == "T":
        p = next(sub.rglob("*ses-01_task-train_run-01_events.tsv"))
        a = collections.defaultdict(list)
        exclude = set()
        for r in rows(p):
            if r["trial_type"] == "image":
                c = int(r["tot_img_number"])
                if int(r["block"]) == 2:
                    a[c].append(int(r["sample"]))
                else:
                    exclude.add(c)
        seq = [
            [h, c, i]
            for c, v in a.items()
            if c not in exclude and len(v) == 2
            for h, i in enumerate(v)
        ]
        yield p, np.array(sorted(seq, key=lambda r: r[2]))
    elif d == "A":
        pl = [p for p in paths("A", s) if re.search(r"ses-0[13]_task-images_run-0[56]_", p.name)]
        exclude = {
            int(r["value"])
            for p in pl
            if "run-05_" in p.name
            for r in rows(p)
            if r["trial_type"] == "stim_train"
        }
        for h, p in enumerate([p for p in pl if "run-06_" in p.name]):
            yield (
                p,
                np.array(
                    [
                        [h, int(r["value"]), int(r["sample"])]
                        for r in rows(p)
                        if r["trial_type"] == "stim_train" and int(r["value"]) not in exclude
                    ]
                ),
            )
    else:
        p = paths("O", s)[0]
        yield p, np.array([[int(run > 4), y + 1, i + 560] for run, y, i in cells("O", p)])


def features(id):
    """Extract nine 20 ms bins from each posterior channel before matching labels."""
    d = id[0]
    x = []
    index = []
    log = []
    for p, t in selected_events(id):
        src = p.with_name(
            p.name.replace("events.tsv", "eeg." + dict(T="bdf", A="edf", O="vhdr")[d])
        )
        with getattr(mne.io, "read_raw_" + dict(T="bdf", A="edf", O="brainvision")[d])(
            src, verbose="ERROR"
        ) as raw:
            fs = raw.info["sfreq"]
            assert fs == (256 if d == "A" else 1000)
            order = [raw.ch_names.index(c) for c in CH]
            edges = np.rint(np.arange(0, 181, 20) * fs / 1000).astype(int)
            t = t[t[:, -1] + edges[-1] <= raw.n_times]
            assert np.min(np.diff(t[:, -1])) >= edges[-1]
            log.append([src.name, len(t), fs])
            # Read in modest blocks to avoid allocating an entire BDF.
            for b in range(0, len(t), 64):
                temp = t[b : b + 64]
                lo = temp[0, 2]
                hi = temp[-1, 2] + edges[-1]
                v = raw.get_data(picks=order, start=lo, stop=hi) * 1e6
                v = v[:, temp[:, 2, None] - lo + np.arange(edges[-1])]
                v -= np.median(v, axis=0, keepdims=True)
                a = np.add.reduceat(v, edges[:-1], axis=-1) / np.diff(edges)
                a -= a[:, :, :2].mean(2, keepdims=True)
                x.append(a.transpose(1, 0, 2))
                index.append(temp)
    ix = np.concatenate(index)
    x = np.concatenate(x)
    labels = np.intersect1d(ix[ix[:, 0] == 0, 1], ix[ix[:, 0] == 1, 1])
    assert len(labels) >= 2 and np.isfinite(x).all()
    use = []
    for h in [0, 1]:
        wh = np.where((ix[:, 0] == h) & np.isin(ix[:, 1], labels))[0]
        if d != "O":
            wh = wh[np.unique(ix[wh, 1], return_index=True)[1]]
        use.append(wh)
    keep = np.concatenate(use)
    return x[keep], ix[keep], log


def score_counts(features, ix, model):
    train = ix[:, 0] == 0
    classes, y = np.unique(ix[:, 1], return_inverse=True)
    assert set(y[train]) == set(y[~train]) == set(range(len(classes)))
    targets = np.eye(len(classes))[y[train]]
    q = y[~train]
    errors, min_gap = [], float("inf")
    for branch in BRANCHES:
        cols = [CHANNELS.index(c) for c in branch.split()]
        a = features[:, cols].reshape(len(y), -1)
        centered = a - a[train].mean(axis=0)
        z = norm(centered)
        design = z[train]
        if model == "cos":
            coef = norm(targets.T @ design).T
        elif model == "ridge":
            coef = np.linalg.solve(design.T @ design + np.eye(design.shape[1]), design.T @ targets)
        else:
            raise ValueError(model)
        scores = z[~train] @ coef

        # The independent implementation checks every pairwise decision.
        z = normalize(centered)
        if model == "cos":
            centers = np.array([z[train & (y == c)].mean(axis=0) for c in range(len(classes))])
            reference = cosine_similarity(z[~train], centers)
        else:
            fit = Ridge(alpha=1, fit_intercept=False, solver="svd")
            reference = fit.fit(z[train], targets).predict(z[~train])
        # Uniform query, then uniform *other* class. Ties favor lower class.
        others = np.arange(len(classes))[None, :]
        off = others != q[:, None]
        delta = scores - scores[np.arange(len(q)), q, None]
        min_gap = min(min_gap, np.min(np.abs(delta[off])))

        def decisions(margin):
            return ((margin > 0) | ((margin == 0) & (others < q[:, None])))[off]

        errors.append(decisions(delta))
        check = reference - reference[np.arange(len(q)), q, None]
        np.testing.assert_array_equal(errors[-1], decisions(check))
    counts = np.bincount(2 * errors[0] + errors[1], minlength=4)
    assert counts.sum() == len(q) * (len(classes) - 1)
    return len(classes), len(q), counts, min_gap


def session_control(id):
    """Apply the separate test-session pipeline and retain 16 trials per class."""
    dest = CACHE / (id + ".npz")
    assert id.startswith("T")
    d, s = id[0], int(id[1:])
    n = 200
    store = [[[] for _ in range(n)] for _ in range(2)]
    log = []
    for p in paths(d, s):
        if not re.search("ses-0[12]_", p.name):
            continue
        a = np.array(list(cells(d, p)), dtype=int)
        if not len(a):
            continue
        path = p.with_name(p.name.replace("events.tsv", "eeg.bdf"))
        raw = mne.io.read_raw_bdf(path, verbose="ERROR")
        fs = raw.info["sfreq"]
        order = [raw.ch_names.index(c) for c in CH]
        assert fs == 1000
        # disjoint windows [-100,0) & [0,500), 20ms bins
        edges = np.rint(np.arange(-100, 501, 20) * fs / 1000).astype(int)
        idx = np.arange(edges[0], edges[-1])
        part = a[:, 0] - 1
        for h in [0, 1]:
            v = a[part == h]
            if not len(v):
                continue
            lo, hi = 0, raw.n_times
            X = raw.get_data(picks=order, start=lo, stop=hi) * 1e6
            X = sosfiltfilt(butter(3, [1, 30], fs=fs, btype="bandpass", output="sos"), X, axis=-1)
            X -= np.median(X, axis=0, keepdims=True)
            scale = 1.4826 * np.median(abs(X), axis=1, keepdims=True)
            assert np.min(scale) > 1e-8, (id, p, scale)
            X = np.clip(X / scale, -6, 6).astype("f")
            valid = (v[:, -1] + idx[0] >= lo) & (v[:, -1] + idx[-1] < hi)
            w = v[valid]
            log.append(
                [
                    path.name,
                    int(lo),
                    int(hi),
                    len(v),
                    len(w),
                    float(scale.min()),
                    float(scale.max()),
                ]
            )
            z = X[:, w[:, 2, None] - lo + idx]
            b = np.add.reduceat(z, edges[:-1] - edges[0], axis=-1) / np.diff(edges)
            for j, (r, y, i) in enumerate(w):
                assert 0 <= y < n
                store[h][y].append((b[:, j, :].astype("f"), r, i))
            del X, z, b
        raw.close()
    counts = np.array([[len(lst) for lst in side] for side in store])
    m = min(16, counts.min())
    assert m >= 12, (id, counts.min(), log)
    x, r, i = [
        np.array([[[k[j] for k in lst[:m]] for lst in side] for side in store]) for j in range(3)
    ]
    assert np.isfinite(x).all()
    np.savez(
        dest.with_suffix(".tmp.npz"), x=x, r=r, i=i, counts=counts, channels=CH, log=json.dumps(log)
    )
    dest.with_suffix(".tmp.npz").replace(dest)


def interrupted(sid):
    records = rows(paths("O", int(sid[1:]))[0])
    extra = set()
    block = []
    for r in records:
        match = re.fullmatch(r"Stimulus/S\s*(\d+)", r["trial_type"])
        if match is None:
            continue
        code, start = int(match[1]), int(r["sample"])
        if 101 <= code <= 108:
            # An earlier, interrupted block or events before any run are
            # preserved for the frozen replication, dropped in a sensitivity check.
            extra.update(block)
            block = []
        elif code == 199:
            assert len(block) == 256
            block = []
        elif 1 <= code <= 64:
            block.append(start + 560)
    assert not block
    return extra


MAIN = [f"{d}{s}" for d in "TA" for s in range(1, 11)] + [
    f"O{s}" for s in [*range(101, 122), *range(201, 223)] if s not in (106, 205)
]
ADDITIONAL = [f"A{s}" for s in range(11, 21)]


def prepare(raw):
    global ROOT
    ROOT = raw
    out = BASE / "data/original"
    window = BASE / "work/window"
    for path in (out, window, CACHE, BASE / "audit"):
        path.mkdir(parents=True, exist_ok=True)
    strict = []
    tasks = []
    for cohort, ids in [("panel", MAIN), ("heldout", ADDITIONAL)]:
        labels = {key: f"C{i:03d}" for i, key in enumerate(sorted(ids))}
        result = []
        for sid in ids:
            print("Preparing", cohort, labels[sid], flush=True)
            db = sid[0]
            if cohort == "panel":
                x, ix, log = features(sid)
                np.savez(window / (sid + ".npz"), x=x, ix=ix, log=json.dumps(log))
            else:
                x, ix = extra((ROOT / DIR["A"]) / ("sub-" + sid[1:]))
            assert x.shape == (len(ix), 17, 9) and np.isfinite(x).all()
            train = ix[:, 0] == 0
            extra_starts = interrupted(sid) if db == "O" else set()
            clean = ~np.isin(ix[:, 2], list(extra_starts))
            assert not np.any(~clean & ~train)
            if db == "O":
                for half in (train, ~train):
                    assert set(collections.Counter(ix[half & clean, 1]).values()) == {16}
            for model in ("cos", "ridge"):
                nc, nq, counts, gap = score_counts(x, ix, model)
                q00, q01, q10, p = counts / sum(counts)
                row = [labels[sid], model, *counts, p]
                if cohort == "panel":
                    row.extend([db, q00, q01, q10])
                result.append(row)
                tasks.append(
                    [
                        cohort,
                        labels[sid],
                        db,
                        model,
                        nc,
                        nq,
                        int(counts.sum()),
                        gap,
                        int(sum(ix[~train, 2] < max(ix[train, 2]))) if db != "A" else 0,
                    ]
                )
                if extra_starts:
                    _, _, adjusted, _ = score_counts(x[clean], ix[clean], model)
                    strict.append(
                        [
                            labels[sid],
                            model,
                            len(extra_starts),
                            p,
                            adjusted[-1] / sum(adjusted),
                            *adjusted,
                        ]
                    )
        cols = "id model n00 n01 n10 n11 p".split()
        if cohort == "panel":
            cols.extend("db q00 q01 q10".split())
        pd.DataFrame(result, columns=cols).to_csv(
            out / f"audit_{cohort}.csv", index=False, lineterminator="\n"
        )
    pd.DataFrame(
        strict, columns="id model dropped_train old_p clean_p n00 n01 n10 n11".split()
    ).to_csv(BASE / "audit/audit_strict_runs.csv", index=False)
    pd.DataFrame(
        tasks, columns="cohort id db model classes queries pairs min_margin interleaved".split()
    ).to_csv(BASE / "audit/decoders.csv", index=False)
    for sid in MAIN[:10]:
        print("Session control", sid, flush=True)
        session_control(sid)
