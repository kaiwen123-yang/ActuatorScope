"""Evaluate seven interventions on each realized GN4 prefix from the two P15H panels."""
import argparse
import json
import sys
from pathlib import Path
import time
import numpy as np
from p15_tables import hash_file, OUT
from p16_pools import PANELS

ROOT = OUT.parent
WORK = ROOT/"local/p16"
sys.path.insert(0, str(ROOT/"tools/deploy"))


def inputs(folder, panel):
    cfg = json.loads((OUT/"p15_final_roll.json").read_text())["configs"][panel]
    assert cfg["root"] == PANELS[panel][0] and cfg["parents"] == 32 and not cfg["hardware"]
    src = folder/"roll"/panel/"plant.npz"
    meta = json.loads(src.with_suffix(".done").read_text())
    assert meta == dict(config=cfg, sha=hash_file(src), exit=0)
    with np.load(src, allow_pickle=False) as f:
        data = {k:f[k] for k in f.files}
    np.testing.assert_array_equal(data["parent"], np.arange(32).repeat(8))
    return data, meta["sha"]


def replay(d, seq):
    """Independent forward integration under forced indices and live low-level feedback."""
    from p13_runtime import sim
    n, k, _ = seq.shape
    ids = np.repeat(np.arange(n),k)
    x, param = d["cut"][ids], d["params"][ids]
    y = []
    for tick, t in enumerate(range(0,200,17)):
        j = seq[:,:,tick].ravel()
        u = d["plan"][ids,j,t:t+17]
        a,x1,_ = sim.simulate(x, param, u[:,None], d["gain"][ids,j,None])
        x = x1[:,0]
        y.append(a[:,0])
    return np.concatenate(y,axis=1).reshape(n,k,200)


def measure(lib, d, seed, reference):
    from p14_cause_api import intervene, disturbance
    n = len(d["parent"])
    req = np.full((n,85,12),-1,np.int8)
    for t in range(12):
        req[:,1+7*t:8+7*t,t] = np.arange(7)
    res = intervene(lib,d,d["committed"],req,*disturbance(d,seed),workers=1)
    gn = res["policy"][:,0]
    np.testing.assert_array_equal(gn,reference)
    orig = res["y"][:,0]
    q = res["cost"][:,1:].reshape(n,12,7)
    seq = np.broadcast_to(gn[:,None,:]//7,(n,84,12)).copy()
    for j in range(12):
        sl = slice(7*j,7*j+7)
        seq[:,sl,j] = np.arange(7)
        y = res["y"][:,1+7*j:8+7*j]
        np.testing.assert_array_equal(y[np.arange(n),gn[:,j]//7],orig)
        np.testing.assert_array_equal(y[:,:,:17*j],np.repeat(orig[:,None,:17*j],7,axis=1))
    copied = replay(d,seq)
    follow = (1000*np.sqrt(((copied-d["ref"][:,None])**2).mean(-1))).reshape(n,12,7)
    np.testing.assert_array_equal(follow[:,-1],q[:,-1])
    return q, follow, orig


def compute(depth, panel, pilot):
    from p14_cause_api import library
    lib = library(WORK/"build")
    data, digest = inputs(depth,panel)
    root = PANELS[panel][0]
    source = OUT/"p15_final_roll.npz"
    assert hash_file(source) == json.loads(source.with_suffix(".json").read_text())["sha"]
    with np.load(source, allow_pickle=False) as f:
        gn = f[panel+"_pairs"][:,0]
        cost = f[panel+"_rms"][:,0]
    parts = []
    for i in range(0,64 if pilot else 256,32):
        sl = slice(i,i+32)
        d = {k:x[sl] for k,x in data.items()}
        cached = WORK/panel/f"b_{i}.npz"
        spec = dict(root=root,plant=digest,part=i,script=hash_file(Path(__file__)),
                    native=hash_file(ROOT/"tools/deploy/p14_cause_core.cpp"))
        start = time.monotonic()
        if cached.exists():
            receipt = json.loads(cached.with_suffix(".json").read_text())
            assert receipt == dict(config=spec,sha=hash_file(cached))
            with np.load(cached,allow_pickle=False) as f:
                q,follow,y = f["q"], f["follow"], f["y"]
        else:
            q,follow,y = measure(lib,d,root,gn[sl])
            old = depth/"roll"/panel/f"run_{i:03d}.npz"
            assert hash_file(old) == json.loads(old.with_suffix(".done").read_text())["sha"]
            with np.load(old, allow_pickle=False) as f:
                np.testing.assert_array_equal(y,f["y"][:,0])
            cached.parent.mkdir(parents=True,exist_ok=True)
            np.savez(cached,q=q,follow=follow,y=y)
            cached.with_suffix(".json").write_text(json.dumps(dict(config=spec,sha=hash_file(cached))))
        for mat in (q,follow):
            np.testing.assert_allclose(np.take_along_axis(mat,gn[sl,:,None]//7,axis=-1)[:,:,0],
                          np.broadcast_to(cost[sl,None],(32,12)),atol=1e-9,rtol=0)
        print(panel,i,len(y),round(time.monotonic()-start,3),"s",flush=True)
        parts.append((q,follow))
    if not pilot:
        a,b = (np.concatenate(v) for v in zip(*parts))
        target = OUT/f"p16_q_{panel}.npz"
        np.savez_compressed(target,q=a,follow=b)
        receipt = dict(root=root,plant=digest,source=hash_file(source),generator=hash_file(Path(__file__)),
                       digest=hash_file(target),replay=True,parents=32,hardware=False)
        target.with_suffix(".json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("depth",type=Path)
    parser.add_argument("panel",choices=PANELS)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    compute(args.depth,args.panel,args.pilot)
