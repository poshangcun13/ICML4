"""Rebuild the three main figures from the frozen data files."""

import os
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from figure3 import render as render_bounds
from figure_fonts import (
    blue,
    compact_triplet,
    datasets,
    gray,
    groups,
    key,
    label,
    navy,
    orange,
    root,
    save_plot,
    teal,
    use_times_new_roman,
)
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator
from scipy.special import ndtr

os.chdir(root)
Path("figures").mkdir(exist_ok=True)


def r(e, f="results"):
    return pd.read_csv(f"data/{e}/{f}.csv", float_precision="round_trip")


def unit(a):
    a.set_ylim(-0.022, 1.03)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])


def transition():
    f, a, b, c = compact_triplet(1.655, (19.5, 19.5))
    curves = r("original", "curves")
    laws = r("E04")
    opts = {
        64: ("#7F54A4", ":", "D"),
        256: (orange, "-", "o"),
        1024: (blue, "-", "s"),
        65536: (teal, "-.", "^"),
    }
    leg = []
    for n, (color, style, mark) in opts.items():
        leg.append(
            Line2D([], [], color=color, ls=style, marker=mark, mfc="white", label=f"$n={n}$")
        )
    leg.append(Line2D([], [], ls="--", color=navy, label=r"$\Phi(z)$"))
    key(f, leg)
    for ax, letter, name, law in [
        (a, "a", "Binary", None),
        (b, "b", "Uniform", "uniform"),
        (c, "c", "Beta(5,5)", "beta55"),
    ]:
        unit(ax)
        ax.set_xlim(-3.08, 3.08)
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
        x = np.linspace(-3, 3, 240)
        for n in [256, 1024, 65536] if law is None else [64, 256, 1024]:
            color, style, mark = opts[n]
            if law is None:
                d = curves[(curves.n == n) & (abs(curves.z) <= 3.03)].sort_values("z")
                risk = d.ratio
            else:
                d = laws[(laws.n == n) & laws.main & (laws.law == law)].sort_values("z")
                ax.fill_between(
                    d.z.to_numpy(), d.lo.to_numpy(), d.hi.to_numpy(), color=color, alpha=0.23
                )
                risk = d.R
            assert len(d) > 15
            ax.plot(
                d.z,
                risk,
                marker=mark,
                markevery=max(2, len(d) // 6),
                ms=2.8,
                mfc="white",
                mew=0.78,
                color=color,
                ls=style,
                lw=1.17,
            )
        ax.plot(x, ndtr(x), "--", color=navy, lw=1.04)
        label(ax, letter, name + r",  $z$")
    a.set_ylabel("Normalized risk")
    save_plot(f, "transition")


def swarm(ax, center, vals):
    """Greedy disk packing. Only horizontal display coordinates may move."""
    scale = ax.transData.transform
    conv = 72 / ax.figure.dpi
    X, Y = scale((center, 0))
    step = (scale((center + 1, 0))[0] - X) * conv
    ysort = np.argsort(-vals, kind="stable")
    # Pick an actual display-space spacing that fits within each dataset column.
    for diam in np.arange(3.05, 2.1, -0.05):
        out = np.zeros(len(vals))
        placed = []
        for i in ysort:
            yi = (scale((center, vals[i]))[1] - Y) * conv
            near = [(px, py) for px, py in placed if abs(py - yi) < diam]
            candidates = [0.0]
            for px, py in near:
                gap = np.sqrt(max(0.0, diam**2 - (py - yi) ** 2))
                candidates.extend([px - gap, px + gap])
            fits = [
                v
                for v in candidates
                if all((v - px) ** 2 + (yi - py) ** 2 >= diam**2 - 1.0e-7 for px, py in near)
            ]
            dx = min(fits, key=abs)
            out[i] = dx
            placed.append((dx, yi))
        out -= 0.5 * (out.min() + out.max())
        if abs(out).max() + 0.5 * diam <= 0.43 * step:
            return center + out / step, diam
    raise ValueError("Insufficient room for distinct points")


def reporting():
    f, a, b, c = compact_triplet(1.675, (30, 29))
    key(f, groups())
    x = r("E09").query("source=='EEG' & n==1024 & b==1e-6 & d>0")
    y = r("E08").query("source=='EEG' & n==1024 & b==1e-6 & d==.05 & method=='thinning'")
    assert len(x) == 568 and len(y) == 497
    assert (
        not x.duplicated(["db", "table", "d"]).any()
        and not y.duplicated(["db", "table", "rho"]).any()
    )
    a.set_xscale("log")
    a.set_yscale("log")
    a.axhline(1, ls=(0, (3, 2)), color=gray, lw=0.85)
    a.set_ylim(0.00014, 46000)
    a.set_yticks([0.001, 0.1, 1, 100, 10000])
    a.set_xticks([1e-8, 1e-5, 1e-3, 0.1])
    a.set_xticks([1e-7, 1e-6, 1e-4, 1e-2], minor=True)
    a.xaxis.set_minor_formatter(NullFormatter())
    mid = x[x.d == 1e-5]
    total = int(mid.violation.sum())
    assert len(mid) == 71 and total == 52
    assert (mid.violation == (mid.abs_over_b > 1)).all()
    a.annotate(
        f"{total}/{len(mid)} over budget",
        xy=(1e-5, mid.abs_over_b.median()),
        xycoords="data",
        xytext=(0.024, 0.815),
        textcoords="axes fraction",
        ha="left",
        fontsize=8.15,
        arrowprops=dict(arrowstyle="->", shrinkA=1.6, shrinkB=3, lw=0.72, color=navy),
        zorder=5,
    )
    a.yaxis.set_minor_locator(NullLocator())
    a.set_ylabel(r"Absolute bias / budget", labelpad=0.6)
    label(a, "a", r"Weight shift $\delta$")
    grid = np.array([0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0])
    unit(b)
    b.set_xlim(-0.17, 6.17)
    b.set_xticks(np.arange(7), ["0", ".01", ".05", ".10", ".25", ".50", "1"])
    b.set_ylabel("Fraction recovered", labelpad=1.3)
    b.axvspan(3.75, 4.25, color="#E8E8E8", lw=0)
    b.axhline(0.9, ls=(0, (3, 2)), color=gray, lw=0.85)
    b.text(0.05, 0.80, "90%", transform=b.transAxes, fontsize=8.1)
    label(b, "b", r"Tested disclosure $\rho$")
    c.set_ylim(0.585, 1.088)
    c.set_xlim(-0.5, 2.5)
    c.set_yticks([0.6, 0.7, 0.8, 0.9, 1], [".60", ".70", ".80", ".90", "1"])
    c.set_xticks([0, 1, 2], ["THINGS", "Alljoined", "ORHA"])
    c.tick_params(axis="x", labelsize=7.9)
    c.set_ylabel("Fraction recovered", labelpad=1.3)
    label(c, "c", r"Participants at $\rho=0.25$")
    c.axhline(0.9, ls=(0, (3, 2)), color=gray, lw=0.85)
    iq = []
    display = []
    for j, (db, title, col, mark, ls) in enumerate(datasets):
        for ax, frame, var, metric, stat in [
            (a, x, "d", "abs_over_b", "median"),
            (b, y, "rho", "recovery", "mean"),
        ]:
            by = frame[frame.db == db].groupby(var)[metric]
            line = by.agg(stat)
            q = by.quantile([0.25, 0.75], interpolation="linear").unstack()
            if ax == b:
                np.testing.assert_allclose(line.index, grid, rtol=0, atol=0)
            xx = line.index.to_numpy() if ax == a else np.arange(len(grid))
            lo, hi = q.to_numpy().T
            assert (lo > 0).all() if ax == a else np.min(lo) > -1.0e-12
            ax.fill_between(xx, lo, hi, color=col, alpha=0.20, linewidth=0, zorder=1.8)
            ax.plot(
                xx,
                line,
                marker=mark,
                linestyle=ls,
                lw=1.08,
                markersize=3.2,
                color=col,
                mew=0.83,
                mfc="white",
                zorder=3,
            )
            for pos, value in enumerate(line):
                iq.append([metric, db, line.index[pos], stat, value, lo[pos], hi[pos]])
        u = y[(y.db == db) & (y.rho == 0.25)].sort_values("table")
        v = u.recovery.to_numpy()
        k = int((v >= 0.9).sum())
        assert (k, len(u)) == [(4, 10), (11, 20), (35, 41)][j] and min(v) > 0.6 and max(v) < 1.01
        sx, diam = swarm(c, j, v)
        mask = v >= 0.9
        for hit in [False, True]:
            idx = mask == hit
            c.scatter(
                sx[idx],
                v[idx],
                s=((diam - 0.32) if hit else (diam - 0.76)) ** 2,
                marker=mark,
                facecolors=col if hit else "white",
                edgecolors="none" if hit else col,
                lw=0.56,
                zorder=4,
            )
        c.text(j, 1.048, f"{k}/{len(u)}", ha="center", va="center", fontsize=8.4, fontweight="bold")
        for identifier, offset, val in zip(u.table, sx, v):
            display.append([db, identifier, offset, val, val >= 0.9, diam])
    pd.DataFrame(iq, columns=["metric", "db", "setting", "stat", "center", "q25", "q75"]).to_csv(
        "audit/figure4_spread.csv", index=False
    )
    pd.DataFrame(
        display, columns=["db", "table", "x", "recovery", "reaches_target", "spacing_pt"]
    ).to_csv("audit/figure4_participants.csv", index=False)
    save_plot(f, "reporting")


if __name__ == "__main__":
    use_times_new_roman()
    transition()
    render_bounds()
    reporting()
