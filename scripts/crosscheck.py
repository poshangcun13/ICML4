"""Cross-check rounded values and the scope of the main comparisons."""

import os
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


def r(e, f="results"):
    return pd.read_csv(f"data/{e}/{f}.csv", float_precision="round_trip")


os.chdir(Path(__file__).resolve().parents[1])
out = Path("audit")
out.mkdir(exist_ok=True)
answers = []


def check(name, src, raw, written, tol):
    raw = np.array(raw, dtype=float).ravel()
    written = np.array(written, dtype=float).ravel()
    assert len(raw) == len(written)
    for j, (v, y) in enumerate(zip(raw, written)):
        answers.append(
            dict(
                label=name,
                item=j + 1,
                origin=src,
                recomputed=v,
                display_or_check=y,
                absolute_tolerance=tol,
                ok=abs(v - y) <= tol,
            )
        )
        assert abs(v - y) <= tol, (name, j, v, y)


def old(x):
    return r("original", x)


D = r("E03", "refined").set_index(["n", "p", "kind", "value", "group"]).unstack()
check(
    "C1 to D vs B",
    "E03/refined",
    [(D.lb[k] > D.ub.B + 1e-10).sum() for k in ["C1", "C2", "C3", "C4", "D"]],
    [114, 114, 123, 124, 130],
    0,
)
wins = D.lb[["C1", "C2", "C3", "C4", "D"]].gt(D.ub.B + 1e-10, axis=0)
check(
    "Fig. 3c strict counts by target",
    "E03/refined",
    wins.groupby(level="p").sum(),
    [[22, 22, 29, 30, 33], [42, 42, 43, 43, 46], [50, 50, 51, 51, 51]],
    0,
)
check("Fig. 3c denominators", "E03/refined", wins.groupby(level="p").size(), [40, 46, 52], 0)
gained = wins.D & ~wins.C1
check(
    "Fig. 3c extra D separations relative to C1 overall and at 0.1",
    "E03/refined",
    [gained.sum(), gained[gained.index.get_level_values("p") == 0.10].sum()],
    [16, 11],
    0,
)
probe = r("E09").query("source=='EEG' & n==1024 & b==1e-6 & d==1e-5")
check(
    "Fig. 4a tables and violations at 1e-5",
    "E09/results",
    [len(probe), (probe.abs_bias > probe.b + 2e-11).sum()],
    [71, 52],
    0,
)
oh = r("E08").query(
    "source=='EEG' & method=='thinning' & n==1024 & b==1e-6 & rho==.25 & d==.05 & db=='O'"
)
check("Fig. 4b ORHA mean recovery at 0.25", "E08/results", oh.recovery.mean(), 0.940, 0.0005)
check("Fig. 4c ORHA below target at 0.25", "E08/results", (oh.recovery < 0.9).sum(), 6, 0)
q = r("E04").query("main & n==1024 & abs(z)<1e-7").set_index("law").loc[["uniform", "beta55"]]
check(
    "R,lo,hi",
    "E04/results",
    q[["R", "lo", "hi"]],
    [[0.350, 0.343, 0.357], [0.388, 0.381, 0.395]],
    0.0005,
)
check(
    "max deviation near degeneracy",
    "E04/crossings",
    r("E04", "crossings").query("law=='eps3' & n==1024").max_deviation,
    0.99865,
    5e-6,
)
ci = (
    r("E07", "summary")
    .query("panel!='T_test' & protocol=='block' & n==1024 & b==1e-9")
    .set_index("panel")
)
ci = ci.loc[["T_primary", "A_primary", "O_primary"], ["delta_R_lo", "delta_R_hi"]]
check(
    "Table 1 paired interval x1000",
    "E07/summary",
    ci * 1000,
    [[11.75, 21.99], [23.55, 32.20], [20.42, 23.44]],
    0.005,
)
mc = r("E08", "paired_mc")
assert not mc.duplicated(["table", "d", "rho", "n", "method"]).any()
check(
    "paired controls and wide intervals at cap",
    "E08/paired_mc",
    [len(mc), ((mc.reps == 65536) & (mc.R_se * 1.96 > 0.01)).sum()],
    [19872, 399],
    0,
)
check(
    "near constant scale",
    "E04/laws",
    r("E04", "laws").set_index("law").loc["eps3", "s"] * 32,
    0.043,
    0.0005,
)
k = r("E02").query("mode=='moving' & n==16384 & value==.1 & level==.01")
check(
    "moving .1", "E02/results", k.set_index("kind").loc[["b", "bp"]].R, [0.02224, 0.98847], 5e-6
)
# Section 5.7 uses the fixed budget, not the budget scaled by the target.
fixed = k.loc[k.kind == "b"]
assert len(fixed) == 1
rare = fixed.iloc[0]
assert rare.b == 0.01 and rare.p == 0.1 / np.sqrt(rare.n)
audit_mse = rare.p * (1 - rare.p)
np.testing.assert_allclose(rare.R, rare.mse / audit_mse, rtol=1e-12)
check("Sec. 5.7 audit RMSE / p", "E02/results", np.sqrt(audit_mse) / rare.p, 35.76, 0.005)
check("Sec. 5.7 gate RMSE / p", "E02/results", np.sqrt(rare.mse) / rare.p, 5.33, 0.005)
check("Sec. 5.7 gate bias / p", "E02/results", rare.bias / rare.p, 2.36, 0.005)
stress = r("E02")
loss = stress[stress.R > 1]
assert len(loss) == 7 and (loss["mode"] == "fixed").all() and (loss.p == 0.001).all()
check("fixed rate adverse counts", "E02/results", loss.groupby("n").size(), [4, 3], 0)
f = stress.query("mode=='fixed' & p==.001 & n==64 & b==.01").iloc[0]
check(
    "rare risk, bias and audit",
    "E02/results",
    [f.mse, f.bias, f.p * (1 - f.p)],
    [0.002410, 0.009447, 0.000999],
    5e-7,
)
check("rare ratio", "E02/results", f.R, 2.4124, 5e-5)
r256 = stress.query("mode=='fixed' & p==.001 & n==256").set_index("b")
check(
    "rounding near audit risk",
    "E02/results",
    r256.loc[[1e-4, 1e-6]].R,
    [0.999958, 1.000009],
    5e-7,
)
check("budget to moving rate", "E02/results", k.set_index("kind").loc["b"].b_over_p, 12.8, 1e-12)
t = r("E07", "tasks").query("validated_against_panel")
p = t.groupby(["source", "db"])[["train", "queries", "pairs"]].sum()
check(
    "EEG original task totals",
    "E07/tasks",
    p.loc["original"],
    [[707, 707, 49896], [42032, 41984, 2644992], [406, 406, 16344]],
    0,
)
check("EEG additional task totals", "E07/tasks", p.loc["extra"], [727, 727, 52778], 0)
x = (
    r("E07")
    .query("protocol=='iid' & panel!='T_test' & n==1024 & b==1e-9")
    .merge(t[["person", "source"]], on="person")
)
x.loc[x.source == "extra", "db"] = "New"
check(
    "independent means, old and new exports",
    "E07/results and original/panel_check",
    x.groupby("db").R.mean(),
    old("panel_check").set_index("db").sort_index().r9,
    2e-13,
)
z = r("E08").query("source=='EEG' & method=='thinning' & n==1024 & b==1e-6 & rho==.25 & d==.05")
check(
    "quarter successes T,A,O",
    "E08/results",
    z[z.recovery >= 0.9].groupby("db").size().loc[["T", "A", "O"]],
    [4, 11, 35],
    0,
)
miss = r("E08", "first")
miss = miss[miss.thinning_first.isna()]
assert (miss.b == 1e-6).all() and (miss.d == 0.05).all()
assert set(zip(miss["table"].str.split("_").str[0].astype(float), miss.n)) == {
    (0.1, 256),
    (0.01, 4096),
}
check("misses by size", "E08/first", miss.groupby("n").size(), [7, 7], 0)
z = r("E09").query("source=='EEG' & n==1024 & b==1e-9 & d==.001")
check("mean absolute bias", "E09/results", z.abs_bias.mean(), 1.20e-4, 5e-7)
# Original supplementary checks where the extended experiment did not repeat the design.
d = old("thresholds")
# Section 6 uses the exact count curves of the original participants.
# Recompute the predictions from the event rates, before averaging errors.
panel = d.query("seed == 0 and n == 1024")
assert len(panel) == 61 and not panel.duplicated(["db", "id"]).any()
assert panel.db.value_counts().to_dict() == {"T": 10, "A": 10, "O": 41}
q = (1 + 2 * panel.p) / 3
center = panel.n * (q * np.log(3 * q) + (1 - q) * np.log(1.5 * (1 - q)))
adjusted = center + np.log(2 / (1 - q)) + 0.5 * np.log(2 * np.pi * panel.n * q * (1 - q))
scale = np.sqrt(panel.n * q * (1 - q)) * np.log(2 * q / (1 - q))
predicted = 2 * NormalDist().inv_cdf(0.9) * scale
for label, values, field, printed in (
    ("mean width", panel.L90 - panel.L10, "width", 31.95),
    ("predicted width", predicted, "pred_width", 31.72),
    ("midpoint MAE at nK", abs(panel.L50 - center), "first_err", 6.07),
    ("adjusted midpoint MAE", abs(panel.L50 - adjusted), "corr_err", 0.95),
):
    np.testing.assert_allclose(values, panel[field], rtol=1e-10, atol=1e-10)
    check("Sec. 6 " + label, "original/thresholds", values.mean(), printed, 0.005)

x = d.query("seed==0").groupby("n").mean(numeric_only=True)
check(
    "midpoint and width",
    "original/thresholds",
    x[["L50", "first_err", "corr_err", "width", "pred_width"]],
    [
        [24.55, 5.35, 0.93, 16.30, 15.86],
        [82.85, 6.07, 0.95, 31.95, 31.72],
        [313.91, 6.79, 0.98, 63.56, 63.44],
    ],
    0.005,
)
check("mean width ratios", "original/thresholds", x.width_ratio, [1.0285, 1.0074, 1.0019], 5e-5)
check(
    "MC errors",
    "original/thresholds",
    d[d.seed > 0].groupby("n").mc_err.mean(),
    [0.065, 0.134, 0.282],
    0.0005,
)
u = old("new_crossings").query("n==1024")
check(
    "additional sample errors",
    "original/new_crossings",
    u[["first_err", "corr_err"]].mean(),
    [6.080, 0.974],
    0.0005,
)
check("additional sample width", "original/new_crossings", u.width_ratio.mean(), 1.0076, 0.00005)
z = old("row_simulation").merge(d.query("n==1024 and seed==0"), on="id")
check("row MC midpoint", "original/row_simulation", abs(z.L50_x - z.L50_y).mean(), 0.329, 0.0005)
check(
    "row MC risks", "original/row_simulation", z[["r9", "r90"]].mean(), [0.002740, 0.999694], 5e-7
)
v = old("continuous").groupby(["endpoint", "n", "z"]).ratio.mean()
check(
    "continuous legacy",
    "original/continuous",
    v,
    [
        [0.031, 0.053, 0.301],
        [0.025, 0.179, 0.555],
        [0.058, 0.301, 0.682],
        [0.040, 0.179, 0.519],
        [0.078, 0.314, 0.697],
        [0.108, 0.403, 0.782],
    ],
    0.0005,
)
x = (
    old("panel_controls")
    .query("model=='cos'")
    .groupby("db")
    .mean(numeric_only=True)
    .loc[["T", "A", "O", "New"]]
)
check(
    "table of tasks",
    "original/panel_controls",
    x[["avg_acc", "p", "p_ind"]],
    [[0.558, 0.270, 0.197], [0.511, 0.263, 0.239], [0.538, 0.288, 0.213], [0.506, 0.272, 0.243]],
    0.0005,
)
check(
    "artificial risk",
    "original/panel_controls",
    x.ind9,
    [0.02381, 0.00306, 0.00462, 0.00301],
    5e-6,
)
x = old("panel_check").set_index("db").loc[["T", "A", "O", "New"]]
check(
    "independent stress",
    "original/panel_check",
    x[["r9", "lo9", "hi9", "r90"]],
    [
        [0.002838, 0.002644, 0.003014, 0.999995],
        [0.002868, 0.002720, 0.003018, 1],
        [0.002692, 0.002640, 0.002746, 0.999999],
        [0.002783, 0.002707, 0.002868, 1],
    ],
    5e-7,
)
u = old("calibration")
check(
    "calibration",
    "original/calibration",
    u.groupby("m").mean_abs_cond.mean(),
    [0.006002, 0.002994, 0.001496, 0.000748],
    5e-7,
)
check("calibrated bias mean", "original/calibration", u[u.m == 4096].bias.mean(), 4.60e-10, 5e-13)
check(
    "calibrated bias max", "original/calibration", u[u.m == 4096].bias.abs().max(), 1.27e-8, 5e-11
)
w = old("weight_error").query("n==1024 & b==1e-9")
check(
    "signed bias",
    "original/weight_error",
    w[(w.delta > 0.06) & (w.delta < 0.07)].bias.mean(),
    -0.008434,
    5e-7,
)
check("absolute bias", "original/weight_error", w[w.delta == 0.1].abs_bias.mean(), 0.01273, 5e-6)
check(
    "channel MSE",
    "original/weight_error",
    [w[w.delta == d].mse.mean() for d in [0, 0.1]],
    [0.000547, 0.000739],
    5e-7,
)
a = old("identification").query("delta==.001")
check(
    "identification",
    "original/identification",
    [a.width.min(), a.width.max()],
    [0.001415, 0.001774],
    5e-7,
)
a = old("robust").query("d==.001")
assert a.lower.min() >= 0.9999978
check("robust candidate", "original/robust", a.candidate.mean(), 0.9999987, 5e-8)
check(
    "split risk",
    "original/split_check",
    old("split_check").query("digits==9").groupby("db").best.mean().loc[["T", "A", "O"]],
    [0.03959, 0.03611, 0.01379],
    5e-6,
)
ext = old("two_sided_check").pivot(index=["task", "model"], columns="n", values="ratio")
check(
    "digits and wine",
    "original/two_sided_check",
    ext,
    [
        [1, 1, 0.9928],
        [1, 0.9998, 0.6893],
        [0.113, 0.0027, 0.0003],
        [1, 0.9999, 0.9173],
        [1, 0.9999, 0.9173],
        [0.9996, 0.3584, 0.0006],
    ],
    0.00005,
)
pd.DataFrame(answers).to_csv(out / "values.csv", index=False)
print(len(answers), "rounding and cross-study checks passed")
