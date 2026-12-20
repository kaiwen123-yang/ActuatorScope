"""P17 four-world 49-plan simulation. Fit from received history, evaluate separately."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
from p15_tables import OUT, hash_file

ROOT = OUT.parent
WORK = ROOT / "local/p17"
SOURCE = ROOT / "tools/deploy/p17_drive.cpp"
METHODS = ["gn4", "finite", "full", "local", "grid", "grid_finite", "grid200"]
PANELS = {"p16": (16000101, 128, 1., 1.), "p15": (15121911, 128, 1., 1.),
          "validation": (16000102, 256, 1., 1.), "nominal": (16000105, 256, 1., 1.),
          "inertia": (16000105, 256, 1.30, 1.), "friction": (16000105, 256, 1., 1.25),
          "both": (16000105, 256, 1.30, 1.25)}


def config():
    from p16_shadow import SOURCES
    files = [Path(__file__), SOURCE, *SOURCES, ROOT/"tools/p11_physics.py",
             ROOT/"tools/p11_family.py", ROOT/"tools/p12_gate.py", ROOT/"tools/p13_contact.py"]
    return dict(methods=METHODS, panels={k:list(v) for k,v in PANELS.items()}, hardware=False,
                timed=False, sha={x.relative_to(ROOT).as_posix():hash_file(x) for x in files})


def build():
    from p16_shadow import rt, data
    key = hashlib.sha256(json.dumps(config(), sort_keys=True).encode()).hexdigest()[:16]
    with patch.object(rt, "SOURCE", SOURCE):
        e = rt.Engine(WORK / "build" / key)
    data.fam._LIB = e.lib.rollout
    p, i = ct.c_void_p, ct.c_int
    e.lib.drive17_init.argtypes = [p,p,i]
    e.lib.drive17_next.argtypes = [p,i,i,p,i,p,p,p]
    for fn in (e.lib.drive17_init, e.lib.drive17_next):
        fn.restype = i
    return e


def sample(panel, offset):
    from p16_shadow import data, disturbance
    import p13_contact_menu as menu
    seed, size, inertia, friction = PANELS[panel]
    original = menu.hp.independent_design

    def changed(pid, root):
        row = original(pid, root)
        row[1][:,4] *= inertia
        row[1][:,15] *= friction
        return row

    with patch.dict(data.SPLITS, {"p17": (seed,size)}), patch.object(menu.hp,"independent_design",changed):
        d, pre = data.raw("p17",offset,8)
    s, z = disturbance(d, seed)
    assert np.all(s < np.arange(200)) and (s[:,3:] >= 0).all()
    # Hash exogenous quantities, never the motion response or a feedback-derived menu.
    inputs = [d["rx"][:,:,0], d["ref"], s, z, d["rx"][:,:,[3,4,6,7]]]
    digest = hashlib.sha256(b"".join(a.tobytes() for a in inputs)).hexdigest()
    return d, pre, s, z, digest


def execute(e, rx, plan, gain, ref, pre, method, step):
    from p16_shadow import rt
    packet = rt.packets(rx[200:], 40)
    forecast, params, weights = np.empty((49,200)), np.empty((4,16)), np.empty(4)
    indices, actual, last = [], [], 0
    with rt.Observer(e,rx[:200],plan,gain,ref,pre,cut=200,signed=False,events=False) as m:
        k = e.lib.drive17_init(m.ptr,packet.ctypes.data,method)
        assert k == (200 if method in (0,1,6) else 240)
        for t in range(0,200,17):
            j = e.lib.drive17_next(m.ptr,t,last,packet.ctypes.data,method,
                                   forecast.ctypes.data,params.ctypes.data,weights.ctypes.data)
            assert 0 <= j < 49
            last = j//7
            indices.append(j)
            raw, y = step(last)
            actual.append(y)
            packet = rt.packets(raw,len(raw))
    assert np.isfinite(forecast).all() and abs(weights.sum()-1.) < 1e-10
    return indices,np.concatenate(actual),forecast,params,weights


def block(e, panel, offset):
    from p16_shadow import SelectedPlant, replay
    from p13_data import truth49
    d, pre, src, noise, digest = sample(panel,offset)
    n, k = len(pre), len(METHODS)
    pairs = np.empty((n,k,12), np.uint8)
    actual, pred = np.empty((n,k,200)), np.empty((n,k,49,200))
    par, w = np.empty((n,k,4,16)), np.empty((n,k,4))
    for i in range(n):
        for j in range(k):
            obj = SelectedPlant(d,i)
            obj.source, obj.noise = src[i], noise[i]
            obj.stale = np.diff(src[i],prepend=-1)==0
            obj.stale[:3],obj.stale[3] = True,False
            row = execute(e,*(d[x][i] for x in ("rx","plan","gain","ref")),pre[i],j,obj.step)
            pairs[i,j],actual[i,j],pred[i,j],par[i,j],w[i,j] = row
    np.testing.assert_array_equal(replay(d,pairs//7),actual)
    for a,b in [(0,1),(4,5)]:
        np.testing.assert_array_equal(pred[:,a],pred[:,b])
        np.testing.assert_array_equal(pairs[:,a,0],pairs[:,b,0])
    # Only the scoring side can evaluate other branch outcomes or compare hidden quantities.
    truth = truth49(d)*1000.
    cost = 1000*np.sqrt(((actual-d["ref"][:,None])**2).mean(-1))
    price = np.sqrt(((truth-1000*d["ref"][:,None])**2).mean(-1))
    regret = np.take_along_axis(price,pairs[:,:,0],1)-price.min(1)[:,None]
    err = pred-truth[:,None]
    position = np.sqrt((err**2).mean((2,3)))
    effect = np.sqrt(((err[:,:,1:]-err[:,:,:1])**2).mean((2,3)))
    # Vote with the four history weights after snapping continuous estimates to the menu.
    hits = []
    for a, levels in [(7,[1,2,3,4]),(10,[1.,.45,.22]),(11,[5.,12.,1e4]),(12,[1250.,5000.,1e8])]:
        closest = np.abs(par[:,:,:,a,None]-levels).argmin(-1)
        vote = (np.eye(len(levels))[closest]*w[:,:,:,None]).sum(2).argmax(-1)
        hits.append(np.asarray(levels)[vote] == d["params"][:,a,None])
    if panel in ("p15","p16"):
        ref = {"p15":"p15_replica_stats","p16":"p16_shadow" if offset<32 else "p16_recheck"}[panel]
        with np.load(OUT/(ref+".npz"),allow_pickle=False) as z:
            start = (offset-(32 if ref=="p16_recheck" else 0))*8
            ix = slice(start,start+n)
            baseline = z["action" if panel=="p15" else "acts"][ix,0]
            score = z["cost" if panel=="p15" else "tracking"][ix,0]
            np.testing.assert_array_equal(pairs[:,0]//7,baseline)
            np.testing.assert_allclose(cost[:,0],score,rtol=0,atol=1e-10)
    return dict(cost=cost, pairs=pairs, position=position, effect=effect, regret=regret,
                hit=np.stack(hits,axis=2), inputs=np.array([digest]))


def part(panel, offset, e=None):
    path = WORK / panel / f"{offset:03}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = path.with_suffix(".json")
    cfg = dict(config=config(),panel=panel,offset=offset,exit=0)
    if e is not None and not meta.exists():
        start = monotonic()
        out = block(e,panel,offset)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**out)
        tmp.replace(path)
        meta.write_text(json.dumps(dict(cfg,digest=hash_file(path))))
        print(panel,offset,"PASS",round(monotonic()-start,2),flush=True)
    assert json.loads(meta.read_text()) == dict(cfg,digest=hash_file(path))
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def collect(panels):
    for panel in panels:
        parts = [part(panel,i) for i in range(0,PANELS[panel][1],8)]
        dest = OUT/f"p17_{panel}.npz"
        np.savez_compressed(dest, **{k:np.concatenate([p[k] for p in parts]) for k in parts[0]})
        dest.with_suffix(".json").write_text(json.dumps(dict(config=config(),panel=panel,
            digest=hash_file(dest),parts=len(parts)),indent=2,sort_keys=True)+"\n",encoding="utf8")
        print("collected",panel,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panels",nargs="+",choices=PANELS)
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--worker",type=int,default=0)
    cli.add_argument("--limit",type=int)
    cli.add_argument("--collect",action="store_true")
    args = cli.parse_args()
    assert len(set(args.panels)) == len(args.panels)
    if args.collect:
        collect(args.panels)
    else:
        assert 0 <= args.worker < args.jobs
        jobs = [(p,i) for i in range(0,256,8) for p in args.panels
                if i < min(PANELS[p][1],args.limit or 256)]
        e = build()
        for p,i in jobs[args.worker::args.jobs]:
            part(p,i,e)
