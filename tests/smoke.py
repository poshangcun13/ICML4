"""Offline checks. No recordings, manuscript outputs or external files required."""

import importlib.metadata
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from src import baselines, eeg, laws, low, mismatch, opt, prepare, recovery, refine
from src.base import G, rvec, weights
from src.sources import BASE, inputs

from tests import numerics


def check_decoding():
    # Matching labels in two separated folds with a deterministic tie rule.
    rng = np.random.default_rng(42)
    v = rng.normal(size=(16, 17, 9))
    ix = np.column_stack((np.repeat([0, 1], 8), np.tile(np.arange(8), 2), 200 * np.arange(16)))
    codes, _ = eeg.decode(v, ix, "T", False)
    for method in ("cos", "ridge"):
        nc, nq, c, gap = prepare.score_counts(v, ix, method)
        assert nc == nq == 8 and c.sum() == 56 and gap > 0
        if method == "cos":
            np.testing.assert_array_equal(c, np.bincount(codes.ravel(), minlength=4))
    y = np.array([[0, 0, 0], [1, 1, 0], [1, 1, 1]])
    for mode in G["E07"]["protocol"]:
        mass, _ = eeg.protocol(y, 6, mode)
        assert np.isclose(sum(mass), 1)
    assert eeg.protocol(y, 12, "without")[0] is None


def check_disclosure(path):
    c = np.array([0.4, 0.2, 0.15, 0.25])
    w = weights(0.05)
    q = w @ rvec(c)
    lo, hi, a, b = mismatch.endpoints(q, w)
    assert lo < c[3] < hi and np.isclose(w @ rvec(a), w @ rvec(b))
    config = {"b": [1e-3], "rho": [0, 0.25, 1.0], "d": [0.05]}
    arr, mass = recovery.conditional(path, [("synthetic", "sim", "test", c)], [32], config)
    assert np.isclose(arr[0, 0, 0, 0], c[3] * (1 - c[3]))
    idx, p, _ = mass[32, 0.05, 0.25]
    assert abs(idx @ p - 32 * 3 * 0.25 * w.min()) < 1e-10
    *_, n, obs, se = recovery.sample(256, 0.05, 0.25, "test", c, True)
    assert n == 4096 and abs(obs - 3 * 0.25 * w.min()) < 7 * se


def check_small_grids(tmp):
    data = tmp / "data"
    scripts = tmp / "scripts"
    scripts.mkdir()
    data.mkdir()
    shutil.copyfile(BASE / "scripts/replay.py", scripts / "replay.py")
    shutil.copyfile(BASE / "configs/grid.json", data / "grid.json")
    for name in ("E01", "E03"):
        folder = data / name
        folder.mkdir()
        opt.run(folder, True)
        # Include an off-center grid point that exercises interval refinement.
        n, z = (64, 1) if name == "E01" else (32, 2)
        opt.item((folder / "certificates", name, n, 0.5, "z", z))
        refine.update(folder)
        t = pd.read_csv(folder / "refined.csv")
        assert len(t) and (t.lb <= t.ub).all()
    subprocess.run([sys.executable, "-B", str(scripts / "replay.py")], check=True)
    for name in ("E01", "E03"):
        x = pd.read_csv(tmp / f"audit/{name}_replay.csv")
        assert len(x) and x.verified.all()
    for key, module in [("E02", low), ("E05", baselines)]:
        folder = data / key
        folder.mkdir()
        total, done, excluded = module.run(folder, True)
        assert done == total > 0 and not excluded
    assert laws.true("beta55")["t"] == 2
    assert laws.true("uniform")["t"] < 2
    laws.job((tmp, 64, laws.true("three"), True))
    assert (tmp / "three_64.csv").stat().st_size > 0


def main():
    assert __debug__
    for line in (BASE / "requirements.txt").read_text().splitlines():
        package, pin = line.split("==")
        installed = importlib.metadata.version(package)
        if installed != pin:
            print(f"Version difference: {package} {installed} (reference {pin})")
    manifest = list(inputs(BASE / "raw"))
    assert len(set(r[1] for r in manifest)) == len(manifest) == 345
    assert all(
        p.is_relative_to(BASE / "raw") and url.startswith("https://") for _, p, url, *_ in manifest
    )
    check_decoding()
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        numerics.run(folder)
        check_small_grids(folder)
        check_disclosure(folder)
    sys.path.insert(0, str(BASE / "analysis"))
    from secondary import classification_errors

    assert list(classification_errors()) == [
        ("digits", 719, [25, 14, 385]),
        ("wine", 72, [2, 2, 9]),
    ]
    print("Offline smoke checks passed.")


if __name__ == "__main__":
    main()
