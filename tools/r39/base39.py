"""D57 offline workspace. No device I/O."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(CODE/"tools/r38"))
from core38 import read, sha, write, load, save, signed, SEEDS
RUN = Path(os.environ['RUN']).resolve()
OUT = RUN/'r39'
DOC = CODE/'experiments/r39'
SRC = CODE/'tools/r39'
assert __debug__ and not os.environ.get('PYTHONOPTIMIZE')


def table(f):
    with Path(f).open() as h:
        return list(csv.DictReader(h))


def export(f, rows):
    rows = list(rows)
    assert rows
    f = Path(f)
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp = f.with_suffix(f'.part{os.getpid()}')
    with tmp.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    tmp.replace(f)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
