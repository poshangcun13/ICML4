"""Render Figure 3 directly from the E01 and E03 certificate tables."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from figure_fonts import times_family
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETS = ["A", "B", "C1", "C2", "C3", "C4", "D"]
LABELS = ["A", "B", r"C$_1$", r"C$_2$", r"C$_3$", r"C$_4$", "D"]
SERIES = [(0.10, "#D45E00", "s", "--"), (0.25, "#1E76B3", "o", "-"), (0.50, "#00896A", "^", "-.")]


def read_tables():
    def read(experiment):
        return pd.read_csv(
            ROOT / "data" / experiment / "refined.csv", float_precision="round_trip"
        )

    e01, e03 = read("E01"), read("E03")
    # Compare paired bounds at the same sample size, target, and bias setting.
    keys = ["n", "p", "kind", "value"]
    lo = e03.pivot(index=keys, columns="group", values="lb")[SETS]
    hi = e03.pivot(index=keys, columns="group", values="ub")[SETS]
    assert len(lo) == 138 and (lo <= hi).all().all()
    wins = lo[SETS[2:]].gt(hi["B"] + 1e-10, axis=0)
    counts = wins.groupby(level="p").sum()
    counts["settings"] = wins.groupby(level="p").size()
    counts.loc["All"] = counts.sum()
    assert counts.loc["All"].tolist() == [114, 114, 123, 124, 130, 138]
    assert counts["settings"].tolist() == [40, 46, 52, 138]
    gaps = lo[["C1", "D"]].sub(hi["B"], axis=0)
    return e01, e03, counts, gaps


def style():
    font = times_family()
    return {
        "font.family": font,
        "font.serif": [font],
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "text.usetex": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": font,
        "mathtext.it": font + ":italic",
        "mathtext.bf": font + ":bold",
        "mathtext.bfit": font + ":bold:italic",
        "mathtext.sf": font,
        "mathtext.tt": font,
        "mathtext.cal": font,
        "mathtext.fallback": None,
        "axes.linewidth": 0.6,
        "axes.labelpad": 2.2,
        "axes.axisbelow": True,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.edgecolor": "#242424",
        "axes.labelcolor": "black",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.9,
    }


def separation_curves(gaps, counts):
    """Count certified increases larger than t at every observed breakpoint."""
    ticks = np.array([1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
    curves = []
    for p, *_ in SERIES:
        pair = gaps.xs(p, level="p")[["C1", "D"]]
        # A step occurs exactly at each observed gap, with ties removed together.
        values = pair.to_numpy().ravel()
        thresholds = np.unique(np.r_[ticks, values[values > ticks[0]], 0.32])
        assert values.max() < thresholds[-1] and np.isfinite(values).all()
        curve = pd.DataFrame({"p0": p, "threshold": thresholds})
        for name in pair:
            v = np.sort(pair[name].to_numpy())
            curve[name] = len(v) - np.searchsorted(v, thresholds, side="right")
            assert curve[name].iat[0] == counts.loc[p, name]
            assert curve[name].is_monotonic_decreasing and curve[name].iat[-1] == 0
        assert (curve.D >= curve.C1).all()
        curves.append(curve)
    return pd.concat(curves, ignore_index=True), ticks


def draw(e01, e03, curves, ticks):
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 1.73), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.045, h_pad=0.015, wspace=0.012)
    a, b, c = axes
    for ax in axes:
        ax.tick_params(axis="both", direction="out", length=2.4, width=0.6, pad=2)
        ax.grid(axis="y", linestyle=":", color="#BDBDBD", linewidth=0.5)

    for i, (p, color, marker, line) in enumerate(SERIES):
        d = e01.query("n == 64 and p == @p and kind == 'b'").sort_values("b")
        assert np.allclose(d.b, [1e-6, 1e-4, 1e-3, 1e-2], rtol=1e-12, atol=0)
        # Risk reduction is decreasing in the unknown optimal risk.
        low, high = 100 * d.gain_lo, 100 * d.gain_hi
        np.testing.assert_allclose(low, 100 * (1 - d.ub / d.gate_R), atol=1e-10)
        np.testing.assert_allclose(high, 100 * (1 - d.lb / d.gate_R), atol=1e-10)
        opts = dict(
            color=color,
            marker=marker,
            linestyle=line,
            linewidth=1.15,
            markersize=(4.1, 3.2, 3.8)[i],
            markeredgewidth=0.85,
            markerfacecolor="white",
        )
        a.errorbar(
            d.b, (low + high) / 2, yerr=(high - low) / 2, capsize=2.3, elinewidth=0.85, **opts
        )

        s = e03.query("n == 64 and p == @p and kind == 'b' and b == 0.001")
        s = s.set_index("group").loc[SETS]
        assert len(s) == len(SETS)
        b.plot(np.arange(len(SETS)), s.lb, label=rf"$p_0 = {p:.2f}$", **opts)
        group = curves.loc[curves.p0 == p]
        x = group.threshold.to_numpy()
        c.fill_between(x, group.C1, group.D, step="post", color=color, alpha=0.16, lw=0)
        c.step(x, group.C1, where="post", color=color, lw=0.83, ls=(0, (2.5, 1.65)))
        c.step(
            x,
            group.D,
            where="post",
            color=color,
            lw=1.04,
            marker=marker,
            markevery=np.flatnonzero(np.isin(x, ticks)),
            markersize=2.85,
            markerfacecolor="white",
            markeredgewidth=0.82,
        )

    a.set_xscale("log")
    a.set_xticks(10.0 ** np.arange(-6, -1), [rf"$10^{{-{k}}}$" for k in range(6, 1, -1)])
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xlim(5e-7, 2e-2)
    a.set_ylim(-3.5, 62)
    a.set_yticks(range(0, 61, 15), [f"{v}%" for v in range(0, 61, 15)])
    a.set_xlabel(r"$\mathbf{(a)}$  Risk reduction vs. budget $b$")
    b.set_xticks(range(7), LABELS)
    b.set_xlim(-0.34, 6.34)
    b.set_ylim(-0.035, 0.81)
    b.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0", ".2", ".4", ".6", ".8"])
    b.set_xlabel(r"$\mathbf{(b)}$  Optimal risk by constraint")
    c.set_xscale("log")
    c.set_xticks(ticks, [rf"$10^{{-{k}}}$" for k in range(10, 0, -2)])
    c.xaxis.set_minor_locator(NullLocator())
    c.set_xlim(4.2e-11, 0.35)
    c.set_ylim(-1, 55)
    c.set_yticks(range(0, 51, 10))
    keys = [
        mpl.lines.Line2D([], [], label=r"C$_1$", ls=(0, (2.5, 1.65)), lw=0.86, color="0.15"),
        mpl.lines.Line2D([], [], label="D", lw=1.09, color="0.15"),
    ]
    c.legend(
        handles=keys,
        loc="lower left",
        ncols=2,
        handlelength=1.55,
        handletextpad=0.35,
        fontsize=8,
        columnspacing=0.9,
        borderpad=0.22,
    )
    c.set_xlabel(r"$\mathbf{(c)}$  Separations above threshold $t$")
    fig.align_xlabels(axes)
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, borderaxespad=0, borderpad=0)
    return fig


def render():
    e01, e03, counts, gaps = read_tables()
    curves, ticks = separation_curves(gaps, counts)
    (ROOT / "audit").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    counts.to_csv(ROOT / "audit" / "figure3c_counts.csv", index_label="p0")
    curves.to_csv(ROOT / "audit" / "figure3c_curves.csv", index=False)
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(style())
        fig = draw(e01, e03, curves, ticks)
        fig.savefig(
            ROOT / "figures" / "bounds.pdf",
            bbox_inches="tight",
            pad_inches=0.012,
            metadata={"CreationDate": None, "ModDate": None},
        )
        plt.close(fig)


if __name__ == "__main__":
    render()
