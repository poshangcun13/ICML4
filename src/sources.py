"""Versioned public inputs. Downloads are opt-in and verified before use."""

import csv
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

BASE = Path(__file__).resolve().parents[1]
DIR = {"T": "THINGS-EEG2_NEMAR_v1.1.1", "A": "Alljoined_NEMAR_v1.0.2", "O": "ORHA_ds005363"}
ORIGIN = {
    "T": "https://data.nemar.org/nm000232/v1.1.1/",
    "A": "https://data.nemar.org/nm000134/v1.0.2/",
    "O": "https://s3.amazonaws.com/openneuro.org/ds005363/",
}
STIMULI = "ORHA_Stimuli_OSF/stimuli.zip"
STIM_HASH = "e04d57a345c28360bb416e9a4f0e08af1dc04a3a5097b77612da671fc764388d"


def inputs(raw):
    with (BASE / "configs/files.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            d, p = r["dataset"], r["path"]
            root = raw / DIR[d]
            yield d, root / p, ORIGIN[d] + p, int(r["bytes"]), r["algorithm"], r["digest"]
    yield "images", raw / STIMULI, "https://osf.io/download/3mwje/", 3597282, "sha256", STIM_HASH


def verify(path, size, alg, expected):
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected length of {path.name}")
    h = hashlib.new("sha1" if alg == "git" else alg)
    if alg == "git":
        h.update(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    if h.hexdigest() != expected:
        raise ValueError(f"Checksum failed for {path.name}")


def obtain(raw, groups, download=False):
    files = [item for item in inputs(raw) if item[0] in groups]
    for i, (_, path, url, size, alg, expected) in enumerate(files, 1):
        if path.is_file():
            verify(path, size, alg, expected)
        elif download:
            path.parent.mkdir(exist_ok=True, parents=True)
            print(f"Fetching {i}/{len(files)} {path.name}", flush=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as d:
                part = Path(d) / "transfer"
                with urlopen(url, timeout=120) as source, part.open("wb") as out:
                    shutil.copyfileobj(source, out, 2**20)
                verify(part, size, alg, expected)
                if path.exists():
                    raise FileExistsError(path)
                part.rename(path)
        else:
            raise FileNotFoundError(f"Missing {path}. See the data preparation section.")
    print("Checked", len(files), "files and", sum(x[3] for x in files), "bytes", flush=True)
