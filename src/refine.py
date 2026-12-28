"""Rescale the zero law, then verify without trusting solver status."""

import json
import time

import clarabel
import mpmath as mp
import numpy as np
from gmpy2 import mpq, mpz
from scipy import sparse
from scipy.linalg import qr

from src.base import G, measure, pm, qs, save
from src.opt import (
    S,
    T,
    arr,
    certify,
    dual,
    frac,
    testmat,
    tilt,
    upper_obj,
    weights_int,
)


def scaled(n, p, b, pts):
    x = np.repeat([0.0, 1.0], n + 1)
    w = arr(n, np.array([p]))[0]
    rs = np.array([float(y) for y, e in pts])
    W = arr(n, rs)
    s = np.minimum(1.0, b / np.maximum(1e-260, arr(n, np.array([0.0]))[0]))
    h = np.where(rs == 0, b, 1.0)
    M = (W * s) / h[:, None]
    I = sparse.eye(len(x))
    A = sparse.vstack([M, -M, I, -I], format="csc")
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 120
    settings.max_threads = 1
    settings.tol_feas = 1e-11
    settings.tol_gap_abs = 2e-11
    settings.tol_gap_rel = 1e-10
    result = clarabel.DefaultSolver(
        sparse.diags(2 * w * s * s, format="csc"),
        2 * w * (x - p) * s,
        A,
        np.r_[b / h, b / h, 1 - x, x],
        [clarabel.NonnegativeConeT(A.shape[0])],
        settings,
    ).solve()
    raw = np.clip(np.array(result.x) * s + x, 0, 1)
    multipliers = (np.array(result.z[: len(rs)]) - np.array(result.z[len(rs) : 2 * len(rs)])) / h
    return raw, dict(zip(pts, multipliers)), str(result.status)


def correct(n, pts, t, b):
    # Choose well-separated slack columns by pivoted QR, solve the active equalities
    # at high precision. Feasibility is checked again with directed integer errors.
    den = mpz(1) << 250
    u = [mpz(round(v * 2**250)) for v in t]
    A = [weights_int(n, r) for r, d in pts]
    scale = np.array([float(b) if r == 0 else 1 for r, d in pts])
    slack = np.minimum(t, 1 - t)
    mat = np.array(A, dtype=float) / float(S) / scale[:, None]
    rhs = []
    for (r, dr), row in zip(pts, A):
        bias = mpq(sum(v * w for v, w in zip(row, u)), S * den) - r
        target = min(b * mpq(99999999, 100000000), max(-b * mpq(99999999, 100000000), bias))
        rhs.append((target - bias) * den * S)
    ids = qr(mat * slack, mode="economic", pivoting=True)[2][: len(pts)]
    try:
        H = mp.matrix([[int(row[i]) for i in ids] for row in A])
        v = mp.lu_solve(H, mp.matrix([mp.mpf(int(a.numerator)) / int(a.denominator) for a in rhs]))
        for i, inc in zip(ids, v):
            u[i] = max(mpz(0), min(den, u[i] + mpz(int(mp.nint(inc)))))
    except (ZeroDivisionError, ValueError):
        pass
    B = max(
        abs(mpq(sum(v * w for v, w in zip(row, u)), S * den) - r) + mpq(len(u), S) + (n + 2) * dr
        for (r, dr), row in zip(pts, A)
    )
    alpha = min(mpq(1), b / B) if B else mpq(1)
    y, d = alpha.numerator, alpha.denominator
    return [y * j + int(i > n) * (d - y) * den for i, j in enumerate(u)], den * d


def solve(n, p, blo, bhi, group, pts, prior):
    bestL = frac(prior["lower"])
    bestU = frac(prior["upper"])
    cert = {}
    b = float(blo)
    p0 = frac(p)
    grid, mat = testmat(n)
    if group == "D":
        pts = sorted(set(pts + [(mpq(i, 40), mpq(0)) for i in range(41)]))
    for i in range(5 if group == "D" else 1):
        t, lam, status = scaled(n, p, b, pts)
        lb = dual(n, p0, bhi, lam)
        if lb > bestL:
            bestL = lb
            cert.update(dual=[[str(r), str(e), float(v).hex()] for (r, e), v in lam.items()])
        if group != "D":
            U, den = correct(n, pts, t, blo)
            ub = upper_obj(n, p0, U, den)
            if ub < bestU:
                bestU = ub
                cert.update(
                    U=[str(x) for x in U], den=str(den), points=[[str(r), str(e)] for r, e in pts]
                )
        else:
            if b > 1e-10:
                u = np.rint(t * int(T)).astype(np.int64)
                B, _ = certify(n, u, int(b * T), 15)
                alpha = min(mpq(1), blo / B) if B else mpq(1)
                y, d = alpha.numerator, alpha.denominator
                U = [y * int(k) + (d - y) * int(j > n) * T for j, k in enumerate(u)]
                ub = upper_obj(n, p0, U, T * d)
                if ub < bestU:
                    bestU = ub
                    cert.update(u=u.tolist(), B=str(B), alpha=str(alpha))
            if float(bestU - bestL) < 0.001 * p * (1 - p):
                break
            from scipy.signal import find_peaks

            err = abs(mat @ t - grid)
            peaks = find_peaks(err)[0]
            peaks = sorted(peaks, key=lambda i: -err[i])[:10]
            new = sorted(
                set(
                    pts
                    + [(frac(grid[j]), mpq(0)) for j in peaks if err[j] > max(1.000001 * b, 1e-11)]
                )
            )
            if pts == new:
                break
            pts = new
    assert bestU >= bestL
    cert.update(lower=str(bestL), upper=str(bestU), status=status)
    return cert


def update(folder):
    rows = []
    sub = folder / "refinement"
    sub.mkdir(exist_ok=True)
    for fp in sorted((folder / "certificates").glob("*.json")):
        data, _, proofs = json.loads(fp.read_text())
        record = sub / fp.name
        extra = json.loads(record.read_text()) if record.exists() else {}
        pts = None
        for row, proof in zip(data, proofs):
            n, p, g = row["n"], row["p"], row["group"]
            if g in ("A", "B", "D"):
                pts = [(frac(p), mpq(0)), (mpq(0), mpq(0))]
            else:
                h = G["E03"]["u"][int(g[1]) - 1]
                pts.extend(k for k in [tilt(n, p, h), tilt(n, p, -h)] if 0 <= k[0] <= 1)
            if row["width"] > 0.001:
                if g not in extra:
                    start = time.perf_counter()
                    extra[g] = solve(n, p, frac(proof["lo"]), frac(proof["hi"]), g, pts, proof)
                    extra[g]["seconds"] = time.perf_counter() - start
                e = extra[g]
                v = p * (1 - p)
                row["seconds"] += e["seconds"]
                row["lb"] = float(frac(e["lower"])) / v
                row["ub"] = float(frac(e["upper"])) / v
                row["width"] = row["ub"] - row["lb"]
                row["gain_lo"] = max(0, 1 - row["ub"] / row["gate_R"])
                row["gain_hi"] = max(0, 1 - row["lb"] / row["gate_R"])
                if "U" in e or "u" in e:
                    if "U" in e:
                        u = [float(mpq(mpz(k), mpz(e["den"]))) for k in e["U"]]
                    else:
                        a = float(frac(e["alpha"]))
                        u = [a * float(k / T) + (1 - a) * int(j > n) for j, k in enumerate(e["u"])]
                    grid, mat = testmat(n)
                    mx = np.max(abs(mat @ u - grid))
                    row.update(
                        measure(p, np.reshape(u, (2, -1)), pm(n, qs(p))),
                        grid_max_bias=mx,
                        outer_grid_bias=mx if g != "D" else np.nan,
                        proof_bound=row["b"],
                        candidate="refined_table",
                    )
                row["refined"] = True
            else:
                row["refined"] = False
            rows.append(row)
        if extra and not record.exists():
            record.write_text(json.dumps(extra))
        assert all(
            max(y["lb"] for y in data[: j + 1]) <= x["ub"] + 1e-11 for j, x in enumerate(data)
        )
    df = save(folder, "refined", rows)
    print(folder.name, df.groupby("group").width.max().to_dict(), sum(df.width > 0.001))
