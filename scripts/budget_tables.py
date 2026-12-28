"""Rebuild main-text budget tables from the reported binomial sums.
Python 3.9+ standard library. No simulation, parameter search or fitting.
"""

import json
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def read(run):
    with (ROOT / "data" / run / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(DictReader(f))


def compare():
    trials = defaultdict(dict)
    excluded = 0
    for r in read("E05"):
        if r["status"] == "pointwise_only":
            assert r["method"] == "oracle_upper"
            excluded += 1
            continue
        key = int(r["n"]), float(r["p"]), float(r["b"])
        assert r["method"] not in trials[key]
        trials[key][r["method"]] = r
    assert len(trials) == 125 and excluded == 48
    deltas = defaultdict(list)
    clip_count = defaultdict(int)
    best = {}
    mix_lower = 0
    eps = 1e-10
    for key, methods in trials.items():
        n, p, b = key
        assert set(methods) == {
            "gate",
            "clip",
            "audit",
            "mix",
            "split0.25",
            "split0.5",
            "split0.75",
            "cross2",
            "cross5",
        }
        eligible = {}
        for name, r in methods.items():
            ok = float(r["bound"]) <= b + 1e-16
            assert ok == (r["feasible"] == "True")
            assert ok or name == "clip"
            if ok:
                eligible[name] = float(r["R"])
        g = eligible.pop("gate")
        clip_count[b] += int("clip" in eligible)
        mix_lower += int(p == 0.01 and eligible["mix"] < g - eps)
        lowest = min(eligible.values())
        best[key] = dict(
            gate=g,
            alternative=lowest,
            methods=[m for m, r in eligible.items() if r <= lowest + eps],
        )
        deltas[b].append(g - lowest)
    rows = []
    totals = [0] * 3
    for b in sorted(deltas):
        ds = deltas[b]
        counts = [
            sum(d < -eps for d in ds),
            sum(abs(d) <= eps for d in ds),
            sum(d > eps for d in ds),
        ]
        assert sum(counts) == len(ds) == 25
        totals = [x + y for x, y in zip(totals, counts)]
        med = median(ds)
        if abs(med) <= eps:
            med = 0.0
        rows.append(
            " & ".join(
                [f"{b:g}", str(clip_count[b]), *map(str, counts), "$" + f"{med:.4f}" + "$"]
            )
            + r"\\"
        )
    tex = (
        r"""\begin{table}[t]
\centering
\caption{Gate versus best feasible alternative in 25 settings per budget. Lower and Higher refer to gate risk. The gap is gate risk minus alternative risk in audit units. Ties are within $10^{-10}$. Clip counts settings where clipping is feasible.}
\label{tab:budget}
\small
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
$b$ & Clip & Lower & Tied & Higher & Median gap\\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular*}
\end{table}
"""
    )
    (ROOT / "tables/budget.tex").write_text(tex, encoding="utf8")
    return dict(
        lower_tie_higher=totals,
        mix_lower_at_one_percent=mix_lower,
        clip_ineligible=len(trials) - sum(clip_count.values()),
        at_64_025_strict=best[64, 0.25, 0.001],
        at_64_025_loose=best[64, 0.25, 0.05],
    )


def rare():
    data = read("E02")
    assert len(data) == 260
    losses = [r for r in data if float(r["R"]) > 1.0]
    assert all(r["mode"] == "fixed" and float(r["p"]) == 0.001 for r in losses)
    (example,) = [r for r in losses if int(r["n"]) == 64 and float(r["b"]) == 0.01]
    p = float(example["p"])
    series = {
        (int(r["n"]), r["kind"]): r
        for r in data
        if r["mode"] == "moving" and float(r["value"]) == 0.1 and float(r["level"]) == 0.01
    }
    assert len(series) == 10
    rows = []
    for n in sorted({k[0] for k in series}):
        fixed, scaled = (series[n, typ] for typ in ("b", "bp"))
        assert fixed["p"] == scaled["p"] and abs(float(scaled["b_over_p"]) - 0.01) < 1e-14
        cells = [f"{n}", f"{float(fixed['b_over_p']):g}"]
        for rec in (fixed, scaled):
            cells += [f"{float(rec[col]):.4f}" for col in ("h", "R")]
        rows.append(" & ".join(cells) + r"\\")
    tex = (
        r"""\begin{table}[b]
\centering
\caption{Shrinking target $p_n=0.1/\sqrt n$. Before clipping, the scores receive mean total weight $H=\E[n^{-1}\sum_i h_i]$. Both budgets use the same law at each $n$.}
\label{tab:shrinking}
\small
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrrr@{}}
\toprule
& \multicolumn{3}{c}{$b=0.01$} & \multicolumn{2}{c}{$b=0.01p_n$}\\
\cmidrule(lr){2-4}\cmidrule(l){5-6}
$n$ & $b/p_n$ & $H$ & $\mathcal R$ & $H$ & $\mathcal R$\\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular*}
\end{table}
"""
    )
    (ROOT / "tables/shrinking.tex").write_text(tex, encoding="utf8")
    return dict(
        exceedances=len(losses),
        example={k: float(example[k]) for k in ("R", "bias", "mse")},
        contribution_x0=float(example["x0"]) / (p * (1 - p)),
        contribution_x1=float(example["x1"]) / (p * (1 - p)),
        final_fixed_bias_over_target=float(fixed["bias"]) / float(fixed["p"]),
        final_fixed_bias=float(fixed["bias"]),
        final_mean=float(fixed["p"]),
        final_nK=float(fixed["nK"]),
    )


if __name__ == "__main__":
    print(json.dumps(dict(baselines=compare(), rare=rare()), indent=2))
