"""Generate P24 simulation development features. No actuators or held-out data."""
import argparse
import ctypes as ct
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import p19_bench as b
import p19_reference as ref
import p21_cache as pc
from p19_inputs import visible

HERE = Path(__file__).resolve().parent
CAL, NEW = 22122001, 24122001
VIEWS = ("rotor", "hz50", "coarse50")
CODE = {**ref.code(), **pc.SIG, **{p.name:b.digest(p) for p in
        [Path(__file__), HERE/"p24_prefix.cpp", Path(b.__file__).with_name("p19_inputs.py")]}}


def library(root):
    key = hashlib.sha256(json.dumps(CODE, sort_keys=True).encode()).hexdigest()[:16]
    path = root / ("tail_" + key + ".so")
    if not path.exists():
        subprocess.run(["g++", *b.FLAGS, "-I", str(pc.HERE), str(HERE/"p24_prefix.cpp"),
                        "-o", str(path)], check=True)
    lib = ct.CDLL(str(path.resolve()))
    lib.prefix24.argtypes = [ct.c_int] + [ct.c_void_p]*4
    lib.prefix24.restype = None
    return lib


def blind(lib, rx):
    """Freeze 200-slot fit. Only commands from [200,240) are passed to C++."""
    left = np.ascontiguousarray(rx[:, :200], dtype=np.float64)
    cmd = np.ascontiguousarray(rx[:, 200:, 0], dtype=np.float64)
    pred = np.empty((len(rx), 4, 240, 2))
    assert left.shape[1:] == (200,8) and cmd.shape[1:] == (40,) and pc.BANK.shape == (96,16)
    lib.prefix24(len(rx), *(x.ctypes.data for x in (pc.BANK, left, cmd, pred)))
    assert np.isfinite(pred).all()
    return pred


def innovations(rx, pred):
    # Arrival convention follows P21. Source age of 2 ms is a modelling assumption.
    src = np.arange(240) - np.rint(1000*rx[...,3]).astype(int)
    valid = (rx[...,4] == 0) & (src >= 0)
    ix = np.arange(len(rx))[:,None,None]
    y = pred[ix, np.arange(4)[None,:,None], src[:,None,:].clip(0)]
    err = (y - rx[:,None,:,[1,5]].reshape(len(rx),1,240,2)) / np.array([.0006,.08])
    parts = []
    for sl in [slice(0,200), slice(200,240)]:
        ok = valid[:,sl]
        loss = np.square(err[:,:,sl]) * ok[:,None,:,None]
        count = ok.sum(1)
        assert count.min() > 0
        parts.append(np.sqrt(loss.sum(2) / count[:,None,None]))
    return np.stack(parts, axis=1)


def view(d, tr, sensor, label):
    if label == "rotor":
        return visible(sensor,"rotor")["rx"]
    res = b.RES.copy()
    if label == "coarse50":
        res[4] = np.deg2rad(.1)
    with patch.object(b, "RES", res), patch("p19_inputs.RES", res):
        src = sensor if label == "hz50" else {**sensor, **b.sensors(d,tr)}
        x = visible(src, "slow")["rx"]
    valid = np.arange(240)%20 == 4
    assert (x[:,valid,4]==0).all()
    x[:,~valid,4] = 1.
    x[:,~valid,1:3] = 0.
    x[:,~valid,5] = 0.
    x[:,valid,2] = 1000*np.diff(x[:,valid,1], axis=1, prepend=x[:,:1,0])
    return x


def block(args):
    root, seed, start = args
    path = root/f"{seed}_{start:04}.npz"
    meta = path.with_suffix(".json")
    tag = dict(seed=seed, start=start, code=CODE, views=list(VIEWS), steps=64)
    if meta.exists():
        assert json.loads(meta.read_text()) == dict(tag=tag, sha=b.digest(path))
        return start
    with patch.dict(b.SEEDS, dev=(seed,256)):
        d = b.batch("dev", start)
    tr = b.simulate(ref.build(root,True), d, 64)
    sensor = {k:d[k] for k in ("key","u","plan","gain","ref")}
    sensor.update(b.sensors(d,tr), feedback_step=np.array([[.0001]]))
    y = tr["y"][...,[4,2,3]]
    score = 1000*np.sqrt(((y[...,0]-d["ref"][:,None])**2).mean(2))
    result = dict(key=d["key"], y=y.astype("f"), ref=d["ref"], score=score)
    lib = library(root)
    for label in VIEWS:
        rx = view(d, tr, sensor, label)
        pred = blind(lib,rx)
        if start == 0:
            bad = rx[:2].copy()
            bad[:,200:,1:] = np.nan
            np.testing.assert_array_equal(pred[:2],blind(lib,bad))
        diff = innovations(rx,pred)
        parts = []
        for j in range(0,256,64):
            sl = slice(j,j+64)
            parts.append(pc.predict(pc.native(root),rx[sl],d["plan"][sl],d["gain"][sl]))
        for k in parts[0]:
            result[label+"_"+k] = np.concatenate([v[k] for v in parts]).astype("f")
        result[label+"_errors"] = diff.astype("f")
    np.testing.assert_array_equal(result["hz50_rx"][:,:,[0,3,4,5]],
                                  result["coarse50_rx"][:,:,[0,3,4,5]])
    assert np.isfinite(diff).all()
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,**result)
    path.with_suffix(".tmp").replace(path)
    b.store_json(meta,dict(tag=tag,sha=b.digest(path)))
    print("complete", seed, start, flush=True)
    return start


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--pilot", action="store_true")
    a = cli.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    ref.build(a.root,True)
    pc.native(a.root)
    library(a.root)
    tasks = [(a.root,seed,i) for seed in (CAL, NEW) for i in range(0,256,32)]
    if a.pilot:
        block(tasks[0])
        return
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        assert list(pool.map(block,tasks)) == [x[2] for x in tasks]
    print("PASS 2 roots x 8 shards x 3 paired views")


if __name__ == "__main__":
    main()
