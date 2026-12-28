"""Populate Tables 4, 5, 10, 11, 12 from the archived panel and control rows."""

from pathlib import Path

import pandas as pd
from scipy.special import ndtr

root = Path(__file__).resolve().parents[1]
out = root / "tables"
out.mkdir(exist_ok=True)


def read(name):
    return pd.read_csv(root / "data" / "original" / (name + ".csv"), float_precision="round_trip")


def emit(name, rows):
    s = (root / "templates" / (name + ".in")).read_text(encoding="utf-8")
    for i, row in enumerate(rows):
        tag = f"@@ROW{i}@@"
        assert s.count(tag) == 1
        s = s.replace(tag, row + r"\\")
    assert "@@ROW" not in s
    (out / (name + ".tex")).write_bytes(s.encode("utf-8"))


panels = ["T", "A", "O", "New"]
names = ["THINGS", "Alljoined", "ORHA", "Alljoined, new"]
d = read("panel_controls").query("model=='cos'").groupby("db").mean(numeric_only=True)
rows = []
for k, name in zip(panels, names):
    v = d.loc[k]
    rows.append(f"{name} & {v.avg_acc:.3f} & {v.p:.3f} & {v.p_ind:.3f} & {v.ind9:.5f}")
emit("tasks", rows)
d = read("panel_check").set_index("db")
rows = []
for k, name in zip(panels, names[:3] + ["Replication"]):
    v = d.loc[k]
    rows.append(
        f"{name} & {int(v.n)} & {1000 * v.r9:.3f} & [{1000 * v.lo9:.3f}, {1000 * v.hi9:.3f}] & {v.r90:.6f}"
    )
emit("panels", rows)

d = read("thresholds")
exact = d.query("seed==0").groupby("n").mean(numeric_only=True)
sim = d.query("seed>0").groupby("n").mc_err.mean()
rows = []
for n, v in exact.iterrows():
    rows.append(
        f"{n} &{v.L50:.2f}&{v.first_err:.2f}&{v.corr_err:.2f}&{sim[n]:.3f}&{v.width:.2f} / {v.pred_width:.2f}"
    )
emit("crossings", rows)
d = read("continuous").groupby(["endpoint", "n", "z"]).ratio.mean()
rows = []
for n in [32, 128, 512, None]:
    label = r"$\infty$" if n is None else f"{n:<3}"
    values = [ndtr(z) if n is None else d.loc[k, n, z] for k in (0, 1) for z in (-1, 0, 1)]
    rows.append(label + " & " + " & ".join(f"{x:.3f}" for x in values))
emit("continuous", rows)
d = read("two_sided_check")
rows = []
for model, name in [("log", "Logistic"), ("NN", "1-NN"), ("tree", "Tree")]:
    row = [name]
    for task in ["digits", "wine"]:
        v = d[(d.task == task) & (d.model == model)].set_index("n")
        assert v.errors.nunique() == 1 and v.index.is_unique
        row.append(str(int(v.errors.iloc[0])))
        row.extend(f"{v.loc[n, 'ratio']:.4f}" for n in [128, 1024, 8192])
    rows.append(" & ".join(row))
emit("external", rows)
print("Rebuilt Tables 4, 5, 10, 11 and 12")
