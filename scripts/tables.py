import numpy as np
import pandas as pd


def r(e, f="results"):
    return pd.read_csv(f"data/{e}/{f}.csv", float_precision="round_trip")


import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
Path("tables").mkdir(exist_ok=True)


def table(name, cap, head, body, fmt=None):
    br = r"\\" + "\n"
    if not fmt:
        fmt = "l" + "r" * (len(head) - 1)
    source = (
        (
            r"\begin{table}[t]"
            if name == "query"
            else r"\begin{table}[!ht]"
            if name in ["fixed", "moving"]
            else r"\begin{table}[htbp]"
        )
        + "\n"
        + r"\centering"
        + "\n"
        + r"\caption{"
        + cap
        + r"}\label{tab:"
        + name
        + "}\n"
    )
    source += (
        r"\small"
        + "\n"
        + r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"
        + fmt
        + r"@{}}"
        + "\n"
        + r"\toprule"
        + "\n"
        + " & ".join(head)
        + br
        + r"\midrule"
        + "\n"
    )
    for j, row in enumerate(body):
        if name in ["fixed", "moving"] and j and row[0] != body[j - 1][0]:
            source += r"\addlinespace" + "\n"
        source += " & ".join(map(str, row)) + br if row else "\\midrule\n"
    source += "\\bottomrule\n\\end{tabular*}\n\\end{table}\n"
    Path("tables", name + ".tex").write_text(source)


names = {
    "T_primary": "THINGS",
    "A_primary": "Alljoined",
    "O_primary": "ORHA",
    "T_test": "THINGS (second task)",
}
df = r("E07", "summary").query("n==1024 & b==1e-9").set_index(["panel", "protocol"])
rows = []
extra = []
for key, name in names.items():
    x = df.loc[key, "block"]
    if key != "T_test":
        rows.append(
            [
                name,
                int(x.people),
                *[f"{a * 1000:.2f}" for a in (df.loc[key, "iid"].R, x.R, x.delta_R)],
                f"[{x.delta_R_lo * 1000:.2f}, {x.delta_R_hi * 1000:.2f}]",
            ]
        )
    if extra:
        extra.append([])
    for p, lab in [
        ("without", "Without replacement"),
        ("segment", "Segment"),
        ("block", "Query blocks"),
    ]:
        y = df.loc[key, p]
        extra.append(
            [
                name if p == "without" else "",
                lab,
                int(y.people),
                f"{y.R:.6f}",
                "$" + f"{y.delta_R:.6f}$",
                f"$[{y.delta_R_lo:.6f},{y.delta_R_hi:.6f}]$",
            ]
        )
table(
    "query",
    r"Visual EEG at $n=1024$, $b=10^{-9}$. Mean normalized risks and paired increases $\Delta$ (block minus IID) are scaled by $10^3$, including intervals. Percentile intervals use 10,000 participant resamples per dataset.",
    ["Dataset", "$N$", "IID", "Block", r"$\Delta$", r"95\% CI for $\Delta$"],
    rows,
)
table(
    "sampling",
    r"Sampling designs at $n=1024$ and $b=10^{-9}$. Differences $\Delta$ subtract independent sampling risk for the same participants and marginal rates, in unscaled audit units. The second THINGS task reuses participants.",
    ["Panel", "Design", "$N$", "Risk", r"$\Delta$", r"95\% interval"],
    extra,
    "llrrrr",
)
l = r("E04", "laws")
c = r("E04", "crossings").set_index(["law", "n"])
rows = []
labels = [
    "Three points",
    "Five points",
    "Uniform",
    "Beta(5,5)",
    "Beta mixture",
    "Skewed",
    r"$\epsilon=0.1$",
    r"$\epsilon=0.01$",
    r"$\epsilon=0.001$",
    "Constant",
]
for label, x in zip(labels, l.itertuples()):
    v = c.loc[x.law]
    rows.append(
        [
            label,
            f"{x.t:.4f}",
            f"{x.K:.5f}",
            f"{x.s:.5f}",
            *[f"{v.loc[n].max_deviation:.4f}" if x.s else "--" for n in [64, 256, 1024]],
            f"{v.loc[1024].width:.3f}",
        ]
    )
table(
    "lawgrid",
    r"Ten score laws with mean $1/4$. For each $n$, $e_n$ is the largest absolute difference between normalized gate risk and $\Phi(z)$ on the admissible main grid. Width is the estimated span from 10\% to 90\% of audit risk on the log scale at $n=1024$. For constant scores, $z$ is undefined.",
    ["Law", "$t_*$", "$K$", "$s$", "$e_{64}$", "$e_{256}$", "$e_{1024}$", "Width"],
    rows,
)
x = r("E03", "refined")
rows = []
for k in ["A", "B", "C1", "C2", "C3", "C4", "D"]:
    g = x[x.group == k]
    j = g.query("p==.25 & n==64 & b==.001").iloc[0]
    sep = (g.lb.to_numpy() - x[x.group == "B"].ub.to_numpy() > 1e-10).sum()
    lo = np.floor(j.lb * 1e8) * 1e-8
    hi = np.ceil(j.ub * 1e8) * 1e-8
    rows.append(
        [
            k,
            f"{lo:.8f}",
            f"{hi:.8f}",
            int(sep) if k not in ["A", "B"] else "--",
            int((g.width <= 0.001).sum()),
        ]
    )
table(
    "nested",
    r"Outward-rounded bounds for Figure~\ref{fig:bounds}b at $p_0=1/4$. The last two columns count settings out of 138. Separation requires the lower bound to exceed the two-law upper bound by more than $10^{-10}$.",
    ["Set", "Lower", "Upper", "Separated from B", r"Width $\le 0.001$"],
    rows,
)


def fmt(v):
    if pd.isna(v):
        return "--"
    if 0 < v < 1e-4:
        return r"$<.0001$"
    return f"{v:.4f}"


s = r("E02")
th = r("E02", "first")
for mode in ["fixed", "moving"]:
    rows = []
    for (v, k, h), g in s[s["mode"] == mode].groupby(["value", "kind", "level"], sort=False):
        a = th[(th["mode"] == mode) & (th.value == v) & (th.kind == k) & (th.level == h)]
        rows.append(
            [
                f"{v:g}",
                ("$10^{-6}$" if h == 1e-6 else f"{h:g}") + ("$p$" if k == "bp" else ""),
                *[fmt(y) for y in g.sort_values("n").R],
                *[
                    int(y) if pd.notna(y) else "--"
                    for y in a.sort_values("r", ascending=False).first_n
                ],
            ]
        )
    table(
        mode,
        (r"Fixed $p$" if mode == "fixed" else r"Moving $p=c/\sqrt n$")
        + r". Normalized gate risk by sample size. The last two columns give the first tested size at which risk falls strictly below the indicated threshold. A dash means no tested size qualifies.",
        [
            "$p$" if mode == "fixed" else "$c$",
            "$b$",
            "64",
            "256",
            "1024",
            "4096",
            "16384",
            "$<0.5$",
            "$<0.1$",
        ],
        rows,
    )
s = r("E05")
methods = [
    "clip",
    "mix",
    "split0.25",
    "split0.5",
    "split0.75",
    "cross2",
    "cross5",
    "gate",
    "oracle_upper",
]
for n, m in s.groupby("n"):
    rows = []
    for (p, b), g in m.groupby(["p", "b"], sort=False):
        g = g.set_index("method")
        assert g.loc["audit"].R == 1
        vals = []
        for key in methods:
            if key not in g.index:
                vals.append("--")
                continue
            y = g.loc[key]
            val = fmt(y.R)
            if not y.feasible:
                val += r"$^{\times}$"
            vals.append(val)
        rows.append([f"{p:g}", f"{b:g}", *vals])
    table(
        "base" + str(n),
        r"Normalized risk, $n="
        + str(n)
        + r"$. The audit has risk 1. A superscript $\times$ indicates that clipping violates the bias budget.",
        ["$p$", "$b$", "Clip", "Mix", "S25", "S50", "S75", "C2", "C5", "Gate", "U"],
        rows,
    )
rows = []
t = r("E04").query("main & abs(z)<1e-8")
for label, law in zip(labels[:-1], l.law[:-1]):
    g = t[t.law == law].set_index("n")
    vals = []
    for n in [64, 256, 1024]:
        y = g.loc[n]
        vals.extend([fmt(y.R), fmt(1.96 * y.se)])
    rows.append([label, *vals])
table(
    "centers",
    r"Normalized gate risk at $L=nK$. Monte Carlo half-widths $h_n$ equal $1.96$ standard errors. The limit is $0.5$ for every law shown. The constant law has no standardized midpoint.",
    [
        "Law",
        r"$\mathcal R_{64}$",
        "$h_{64}$",
        r"$\mathcal R_{256}$",
        "$h_{256}$",
        r"$\mathcal R_{1024}$",
        "$h_{1024}$",
    ],
    rows,
)
