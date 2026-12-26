"""Shared paths and conventions. Only offline simulated data."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT/"tools/r38"
DOC = ROOT/"experiments/r38"
sys.path.insert(0, str(ROOT/"tools/r37"))
D = Path(os.environ["RUN"]).resolve()/"r38"
assert __debug__ and not os.environ.get("PYTHONOPTIMIZE")
for folder in ["raw", "physics", "logs", "state", "tmp", "models", "results", "pred", "control", "cal"]:
    (D/folder).mkdir(mode=0o700, parents=True, exist_ok=True)
SEEDS = (6101, 6102, 6103)
P1 = ("ordinary", "heavy", "rest", "move", "long", "inertia", "external", "external_mix")
LOOP = ("track", "loaded", "restart", "surprise", "push")
TRAIN = tuple(f"t{k:02d}" for k in range(32))
SPEC = dict(pilot=(3800001, 64, 160, "train"), pilot_shift=(3800002, 64, 160, "future"),
            valid=(3801001, 1024, 160, "train"), price=(3801002, 1024, 160, "train"),
            margin=(3801003, 1024, 160, "train"), risk1=(3801101, 1024, 160, "train"),
            risk2=(3801102, 1024, 160, "train"))
SPEC.update({k: (3800100+j, 1024, (157, 160, 224, 160)[j % 4], "train") for j, k in enumerate(TRAIN)})
SPEC.update({k: (3801200+j, 1024, 224 if k=="long" else 160, k) for j, k in enumerate(P1)})
SPEC.update({k: (3801400+j, 512, 160, case) for j, (k, case) in enumerate(
    zip(LOOP, ("ordinary", "heavy", "restart", "future", "external_mix")))})
PILOT = ("pilot", "pilot_shift")
FIT = ("valid", "price", "margin", "risk1", "risk2")
FLOW = (*TRAIN, *FIT, *P1, *LOOP)
UNSEEN = ((.19,.001,.6,.001,.041), (.37,.011,0.,.004,.058), (.14,.006,1.3,.006,.034))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def signed(*paths):
    return {str(Path(p).resolve().relative_to(ROOT)): sha(p) for p in paths}


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    q = p.with_name(p.name+f".part{os.getpid()}")
    q.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)+"\n")
    q.replace(p)


def save(p, **data):
    p = Path(p)
    assert all(np.isfinite(a).all() for a in data.values())
    p.parent.mkdir(exist_ok=True, parents=True)
    q = p.with_name(p.name+f".part{os.getpid()}")
    with q.open("wb") as f:
        np.savez(f, **data)
    q.replace(p)


def load(p, *keys):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in (keys or z.files)}


def raw(tag, kind="visible"):
    assert tag in SPEC and kind in ("visible","teacher","index")
    return D/"raw"/(tag+(".json" if kind=="index" else f".{kind}.npz"))


def physical(tag):
    assert tag in SPEC
    return D/"physics"/(tag+".npz")


def checked(tag, kind="visible", fields=()):
    m = read(raw(tag, "index"))
    assert m["spec"] == list(SPEC[tag])
    if kind == "physics":
        f = physical(tag)
        g = read(f.with_suffix(".json"))
        assert g["sha"] == sha(f) and g["visible"] == m["visible"]
    else:
        f = raw(tag, kind)
        assert m[kind] == sha(f)
    return load(f, *fields)
