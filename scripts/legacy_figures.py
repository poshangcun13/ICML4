"""Draw Figures 5 and 6 from the derived panels."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from figure_fonts import (
    compact_triplet,
    datasets,
    key,
    label,
    save_plot,
    use_times_new_roman,
)
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]


def data(s):
    return pd.read_csv(ROOT / "data/original" / (s + ".csv"))


blue = "#1E76B3"
orange = "#D45E00"
teal = "#00896A"
navy = "#303030"
gray = "#7F7F7F"


def mid():
    f, a, b, c = compact_triplet(1.93, (28.5, 26.5))
    t = (
        data("thresholds")
        .query("seed==0 and n==1024")
        .merge(
            data("row_simulation")[["id", "L50"]],
            on="id",
            suffixes=("", "_draw"),
            validate="one_to_one",
        )
    )
    assert len(t) == 61
    key(
        f,
        [
            Line2D([], [], marker=m, ls="None", label=title, color=col, ms=4)
            for db, title, col, m, ls in datasets
        ],
    )
    for db, title, col, m, ls in datasets:
        d = t[t.db == db]
        for ax, z in [(a, "first"), (b, "corrected")]:
            ax.scatter(
                d["first"], d.L50_draw - d[z], s=13, marker=m, c=col, alpha=0.88, edgecolor="none"
            )
    for ax in (a, b):
        ax.axhline(0, color=gray, lw=0.66)
        ax.set(xlim=(25, 143), xticks=[40, 80, 120])
    a.set(ylim=(-0.48, 8.3), yticks=[0, 2, 4, 6, 8], ylabel="Midpoint error")
    b.set(ylim=(-0.48, 2.45), yticks=[0, 0.5, 1, 1.5, 2], ylabel="Midpoint error")
    label(a, "a", r"Unadjusted,  $nK$")
    label(b, "b", r"Adjusted,  $nK$")
    r = data("thresholds").query("seed==0").groupby("n").mean(numeric_only=True)
    k = data("thresholds").query("seed>0").groupby(["n", "seed"]).width.mean().unstack()
    j = np.arange(3)
    c.plot(j, r.pred_width, "-", c=navy, lw=1.2, label="Predicted")
    c.scatter(
        j,
        k.mean(axis=1),
        s=20,
        marker="o",
        facecolor="white",
        edgecolor=blue,
        zorder=3,
        label="Simulated",
    )
    c.set(
        ylim=(0, 74),
        ylabel="10–90% width",
        xticks=j,
        xticklabels=["256", "1024", "4096"],
        xlim=(-0.18, 2.18),
    )
    label(c, "c", r"Sample size $n$")
    c.legend(loc="upper left", borderpad=0.13)
    save_plot(f, "locations")


def panels():
    f, a, b, c = compact_triplet(1.93, (28.0, 28.0))
    u = data("audit_risk").query("digits==9")
    t = data("weight_error").query("n==1024 and b==1e-9")
    assert len(u) == 61 and len(t) == 61 * 11
    key(
        f,
        [
            Line2D([], [], marker=m, ls="None", label=title, color=col, ms=4)
            for db, title, col, m, ls in datasets
        ],
    )
    for db, title, col, mark, ls in datasets:
        q = u[u.db == db]
        a.scatter(q.p, 1000 * q.ratio, c=col, marker=mark, s=13, alpha=0.9, edgecolor="none")
        d = t[t.db == db]
        for delta in [-0.1, 0.1]:
            edge = d[d.delta == delta]
            b.scatter(
                edge.delta,
                1000 * edge.abs_bias,
                c=col,
                marker=mark,
                s=10,
                alpha=0.58,
                edgecolor="none",
            )
    a.set(ylabel=r"Normalized risk ($\times10^{-3}$)", ylim=(2, 3.6))
    label(a, "a", r"Joint error $p$")
    r = t.groupby("delta").mean(numeric_only=True)
    b.plot(r.index, 1000 * r.abs_bias, "o-", ms=3.2, c=navy, mfc="white", label="Mean")
    b.set_ylabel(r"Absolute bias ($\times10^{-3}$)")
    b.set_ylim(-1, max(t.abs_bias) * 1100)
    b.legend(loc="upper center", borderpad=0.06)
    c.plot(r.index, 1000 * np.sqrt(r.mse), "s-", ms=3.3, c=navy, mfc="white")
    c.set_ylabel(r"Pooled RMSE ($\times10^{-3}$)")
    c.set(ylim=(0, 31), yticks=[0, 10, 20, 30])
    for ax, i in [(b, "b"), (c, "c")]:
        ax.set(
            xlim=(-0.109, 0.109),
            xticks=[-0.10, -0.05, 0, 0.05, 0.10],
            xticklabels=["−.10", "−.05", "0", ".05", ".10"],
        )
        label(ax, i, r"Weight shift $\delta$")
    save_plot(f, "sensitivity")


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    with mpl.rc_context():
        use_times_new_roman()
        mid()
        panels()
