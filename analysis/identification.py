"""Sharp identified set for an anonymous binary mixture with known weights.
Compare finite impossibility bounds to the misspecified nominal decoder.
"""

import numpy as np
import pandas as pd
from strengthen import OUT, save


def run():
    a = pd.read_csv(OUT / "audit_panel.csv").query("model=='cos'")
    mismatch = pd.read_csv(OUT / "weight_error.csv").query("n==1024 and b==1e-9")
    rows = []
    for r in a.itertuples():
        p = r.p
        for delta in [1e-9, 1e-6, 0.001, 0.01, 1 / 15, 0.10]:
            w = np.array([1 / 3 + delta, 1 / 3 - delta / 2, 1 / 3 - delta / 2])
            l, h = min(w), max(w)
            q = p + w @ np.array([r.q10, r.q01, r.q00])
            assert abs(q - w @ np.array([p + r.q10, p + r.q01, p + r.q00])) < 1e-12
            lo = max(0.0, (q - h) / (1 - h))
            hi = (q - l) / (1 - l)
            assert lo - 1e-13 <= p <= hi + 1e-13
            for t in (lo, hi):
                # q = hi_atom*h + lo_atom*l + t
                hi_atom = (q - t - (1 - t) * l) / (h - l)
                lo_atom = 1 - t - hi_atom
                assert (
                    min(hi_atom, lo_atom) > -1e-6 and abs(q - hi_atom * h - lo_atom * l - t) < 1e-13
                )
            b = 1e-9
            nominal = mismatch[(mismatch.id == r.id) & (abs(mismatch.delta - delta) < 1e-14)]
            if len(nominal):
                assert abs(nominal.iloc[0].q - q) < 1e-13
            rows.append(
                dict(
                    id=r.id,
                    db=r.db,
                    p=p,
                    delta=delta,
                    q=q,
                    b=b,
                    lo=lo,
                    hi=hi,
                    width=hi - lo,
                    lower=max(1 - 2 * b / (hi - lo), 0) ** 2,
                )
            )
    t = save("identification", rows)
    print(
        t.groupby("delta")
        .agg({"width": ["min", "mean", "max"], "lower": ["min", "mean"]})
        .to_string(float_format="%.10f")
    )


if __name__ == "__main__":
    run()
