"""Check both 125-setting grids by their actual keys and distinguish the three risks."""

import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def read(f):
    with (root / "data" / f).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(r):
    return (int(r["n"]), float(r["p"]), float(r["b"]))


rows = read("E01/refined.csv")
a = {key(r): r for r in rows}
b = defaultdict(dict)
for r in read("E05/results.csv"):
    assert r["method"] not in b[key(r)]
    b[key(r)][r["method"]] = r
overlap = set(a) & set(b)
assert len(a) == len(rows) == len(b) == 125 and len(overlap) == 48
assert overlap == set(
    itertools.product((32, 64, 128, 256), (0.05, 0.1, 0.25, 0.5), (0.0001, 0.001, 0.01))
)
assert {k for k, v in b.items() if "oracle_upper" in v} == overlap
assert sum(float(v["ub"]) - float(v["lb"]) <= 0.001 for v in rows) == 113
assert sum(v["kind"] == "b" for v in rows) == 64
errors = []
out = []
for k in sorted(b):
    methods = b[k]
    gate = float(methods["gate"]["R"])
    rivals = [
        (float(r["R"]), name)
        for name, r in methods.items()
        if name not in ("gate", "oracle_upper") and r["feasible"] == "True"
    ]
    risk, best = min(rivals)
    delta = gate - risk
    verdict = "tied" if abs(delta) <= 1e-10 else "lower" if delta < 0 else "higher"
    rec = dict(
        n=k[0],
        p=k[1],
        b=k[2],
        shared=k in a,
        gate=gate,
        baseline=best,
        baseline_risk=risk,
        gate_minus_baseline=delta,
        gate_result=verdict,
        lower=None,
        upper=None,
        certificate_width=None,
        gate_excess_min=None,
        gate_excess_max=None,
    )
    if k in a:
        row = a[k]
        lo, hi = float(row["lb"]), float(row["ub"])
        errors.append(abs(hi - float(methods["oracle_upper"]["R"])))
        assert abs(gate - float(row["gate_R"])) < 2e-11
        assert abs(hi - lo - float(row["width"])) < 2e-11
        rec.update(
            lower=lo,
            upper=hi,
            certificate_width=hi - lo,
            gate_excess_min=max(0.0, gate - hi),
            gate_excess_max=gate - lo,
        )
    out.append(rec)
assert max(errors) < 2e-11
counts = Counter(r["gate_result"] for r in out)
assert counts == dict(lower=70, tied=11, higher=44)
(anchor,) = [r for r in out if key(r) == (64, 0.25, 0.001)]
assert anchor["baseline"] == "cross2" and round(anchor["baseline_risk"], 5) == 0.61604
assert (
    round(anchor["gate"], 5) == 0.29953 and 0.27116 <= anchor["lower"] <= anchor["upper"] <= 0.27147
)
folder = root / "audit"
folder.mkdir(exist_ok=True)
with (folder / "grid_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
    w = csv.DictWriter(stream, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
report = dict(
    optimization=len(a),
    comparisons=len(b),
    shared=len(overlap),
    width_at_most_001=113,
    ranking=counts,
    upper_max_difference=max(errors),
    example=anchor,
)
(folder / "grid_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
