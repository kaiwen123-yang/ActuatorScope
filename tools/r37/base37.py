"""Files, units, signatures and pairing for offline R37. No device I/O."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SRC = Path(__file__).resolve().parent
TOP = SRC.parents[1]
LEGACY = SRC.parent / 'r36'
sys.path.insert(0, str(LEGACY))
RUN = Path(os.environ['RUN']).resolve()
D = RUN / 'r37'
for part in ['logs','state','meta','tmp','models','forecasts','results','p1','p2']:
    (D / part).mkdir(parents=True, exist_ok=True)

SCALE = np.array([.08, 3., 1.7, .08, 1.5, 1.7], 'f')
UNIT = np.array([np.pi/1800, np.pi/252, .01])
SIGMA = np.array([.00065, .018, .015])
SEEDS = (6101, 6102, 6103)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def get(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                              allow_nan=False) + '\n')
    tmp.replace(path)


def save(path, **arrays):
    """Finish one archive before any dependent work sees it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('wb') as fp:
        np.savez(fp, **arrays)
    tmp.replace(path)


def load(path, *keys):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in (keys or z.files)}


def elapsed(t):
    return round(time.perf_counter()-t, 3)


def digest_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        z = np.ascontiguousarray(a)
        h.update(str((z.shape,z.dtype.str)).encode())
        h.update(memoryview(z).cast('B'))
    return h.hexdigest()


def rms(x, axis=-1):
    return np.sqrt(np.mean(np.square(x, dtype='d'), axis=axis))


def metrics(wave, reference=0.):
    """Last axes (..., samples, load-angle rad / shaft N m / current A)."""
    q, shaft, amps = np.moveaxis(wave,-1,0)
    return np.stack((1000*rms(q-reference), abs(amps).max(-1), rms(amps),
                     abs(shaft).max(-1), rms(shaft)), -1)


def delta(cost):
    """Candidate vs plan 0. Positive tracking gain and positive added burden."""
    v = cost - cost[..., :1, :]
    v[..., 0] *= -1
    return v


def pair(x):
    assert len(x) % 2 == 0
    return (x[::2]+x[1::2])/2.


def sign(*paths):
    return {str(Path(p).resolve().relative_to(TOP)):sha(p) for p in paths}
