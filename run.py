"""Reproduce the paper from public inputs or replay its optional numerical archive."""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODULES = dict(
    E01="opt",
    E02="low",
    E03="opt",
    E04="laws",
    E05="baselines",
    E07="eeg",
    E08="recovery",
    E09="mismatch",
)
GRID = ROOT / "configs/grid.json"
ARCHIVE_SHA = "2a308fc6153990b08170f55c648db5ab3348f4cee468e01881206e42537a70a8"


def call(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT, check=True)


def setup():
    for path in ("tables", "audit", "figures", "data"):
        (ROOT / path).mkdir(exist_ok=True)
    target = DATA / "grid.json"
    if target.exists() and json.loads(target.read_text()) != json.loads(GRID.read_text()):
        raise RuntimeError("Grid has changed. Use a clean output directory.")
    shutil.copyfile(GRID, target)


def check_counts():
    expected = json.loads((ROOT / "configs/expected.json").read_text(encoding="utf8"))
    for name, digest in expected["counts"].items():
        content = (ROOT / name).read_text(encoding="utf8").encode("utf8")
        if sha256(content).hexdigest() != digest:
            raise ValueError(
                f"Unexpected decoder panel: {name}. Check recording versions and preprocessing."
            )
    print("Verified both decoder panels.", flush=True)


def original():
    for stage in (
        "strengthen",
        "secondary",
        "controls",
        "row_sim",
        "robust",
        "identification",
        "precision",
    ):
        print("Running", stage, flush=True)
        call("analysis/" + stage + ".py")


def experiment(e, raw):
    import pandas as pd

    folder = DATA / e
    folder.mkdir(exist_ok=True)
    if e == "E05" and not (DATA / "E01/results.csv").exists():
        raise FileNotFoundError("Run E01 first to include the pointwise comparisons.")
    print("Running", e, flush=True)
    module = importlib.import_module("src." + MODULES[e])
    totals = module.run(folder, False, raw) if e == "E07" else module.run(folder, False)
    print("Planned, completed, excluded", totals, flush=True)
    assert totals[0] == totals[1] + totals[2], (e, totals)
    if e in ("E01", "E03"):
        from src.refine import update

        update(folder)
    if e == "E05":
        results = pd.read_csv(folder / "results.csv", float_precision="round_trip")
        keys = ["n", "p", "b"]
        shared = results.loc[results.method == "oracle_upper", keys]
        ref = pd.read_csv(DATA / "E01/refined.csv", float_precision="round_trip").query("kind=='b'")
        ref = shared.merge(ref, on=keys, validate="one_to_one")
        assert len(ref) == 48
        ref = ref.drop(columns="R").rename(columns={"gate_R": "R"})
        ref[keys + ["R", "lb", "ub", "gain_lo", "gain_hi"]].to_csv(
            folder / "oracle_reference.csv", index=False
        )
    if e == "E08":
        results = pd.read_csv(folder / "results.csv", float_precision="round_trip")
        rows = results.query(
            "source=='EEG' and n==1024 and d==.05 and method=='thinning' and b==1e-6 and rho in [.25,.5]"
        )
        assert len(rows) == 142
        cols = "source db table n d rho b method effective recovery omitted_mass".split()
        rows[cols].to_csv(folder / "retained.csv", index=False)


def unpack(archive):
    """Import only data entries from the specific accompanying numerical archive."""
    if DATA.exists() and any(DATA.iterdir()):
        raise FileExistsError("Replay requires a clean checkout with no data/ outputs.")
    if sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Expected the unmodified numerical_reproduction.zip from this paper.")
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=ROOT) as temp:
        hashes = json.loads(z.read("data/hashes.json"))
        assert hashes
        for name, digest in hashes.items():
            target = Path(temp) / name
            assert target.resolve().is_relative_to(Path(temp).resolve() / "data")
            blob = z.read(name)
            assert sha256(blob).hexdigest() == digest, name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
        shutil.copytree(Path(temp) / "data", DATA, dirs_exist_ok=True)
        print("Verified", len(hashes), "archive data files.", flush=True)


def check_render(name, digest):
    import pymupdf

    with pymupdf.open(ROOT / name) as doc:
        assert len(doc) == 1
        kind, ref = doc.xref_get_key(-1, "Info")
        if kind == "xref":
            keys = doc.xref_get_keys(int(ref.split()[0]))
            assert not {"CreationDate", "ModDate"}.intersection(keys), name
        assert not doc.metadata["creationDate"] and not doc.metadata["modDate"]
        image = doc[0].get_pixmap(dpi=144, alpha=False)
        return sha256(image.samples).hexdigest() == digest


def scheme(raw):
    call("-m", "src.observation", "--raw", raw)
    match = check_render(
        "figures/observation.pdf",
        "4663f653a1421a1b7782a413c6ab96ed388ce4ef460986f039f93976e0a60ba3",
    )
    print("Figure 1 pixel match at 144 dpi:", match)


def report(no_plots):
    check_counts()
    call("scripts/replay.py")
    for stage in (
        "check",
        "compare_grids",
        "crosscheck",
        "tables",
        "budget_tables",
        "panel_tables",
        "check_budgets",
    ):
        print("Running", stage, flush=True)
        call("scripts/" + stage + ".py")
    expected = json.loads((ROOT / "configs/expected.json").read_text(encoding="utf8"))
    for name, digest in expected["tables"].items():
        assert (
            sha256((ROOT / name).read_text(encoding="utf8").encode("utf8")).hexdigest() == digest
        ), name
    print("Verified", len(expected["tables"]), "manuscript table sources.", flush=True)
    if no_plots:
        return
    for stage in ("figures", "legacy_figures"):
        call("scripts/" + stage + ".py")
    matches = {name: check_render(name, digest) for name, digest in expected["figures"].items()}
    (ROOT / "audit/figure_matches.json").write_text(json.dumps(matches, indent=2))
    print("Figure matches at 144 dpi:", matches, flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Verification needs assertions. Run without -O.")
    os.environ.update(
        MPLBACKEND="Agg",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    from src.sources import obtain

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in (
        "fetch",
        "check-data",
        "prepare",
        "original",
        "experiments",
        "report",
        "scheme",
        "all",
        "replay",
        "smoke",
    ):
        sub = commands.add_parser(name)
        if name in ("fetch", "check-data", "prepare", "experiments", "scheme", "all"):
            sub.add_argument("--raw", type=Path, default=ROOT / "raw")
        if name in ("fetch", "check-data"):
            sub.add_argument(
                "--groups",
                nargs="+",
                choices=["T", "A", "O", "images"],
                default=["T", "A", "O", "images"],
            )
        if name == "experiments":
            sub.add_argument("--only", nargs="+", choices=list(MODULES), default=list(MODULES))
        if name in ("report", "all", "replay"):
            sub.add_argument("--no-plots", action="store_true")
        if name == "replay":
            sub.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    raw = getattr(args, "raw", ROOT / "raw").resolve()
    action = args.action
    if action == "smoke":
        call("-m", "tests.smoke")
        return
    if action in ("fetch", "check-data"):
        obtain(raw, args.groups, download=action == "fetch")
        return
    if action == "scheme":
        scheme(raw)
        return
    if action == "replay":
        unpack(args.archive.resolve())
    setup()
    if action in ("prepare", "all"):
        from src.prepare import prepare

        obtain(raw, ["T", "A", "O"])
        prepare(raw)
        check_counts()
    if action in ("original", "all"):
        original()
    if action in ("experiments", "all"):
        for e in MODULES:
            if action == "all" or e in args.only:
                experiment(e, raw)
    if action in ("report", "all", "replay"):
        report(args.no_plots)
    if action == "all" and not args.no_plots:
        scheme(raw)


if __name__ == "__main__":
    main()
