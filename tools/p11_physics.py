"""History-only inference. Freeze a multi-world bank and local sensitivity tape."""
import argparse
import json
from itertools import product
from pathlib import Path
import time

import numpy as np

from p11_family import WORK, H, NAMES, P0, start, simulate, load, digest


def residual(rx, tr):
    # Always compare prediction and measurement at the same estimated source time.
    stamp = np.arange(H)-np.rint(1000*rx[:,:,3]).astype(int)
    keep = (stamp>=0) & (rx[:,:,4]==0)
    pred = tr[np.arange(len(tr))[:,None],stamp.clip(0),:2]
    obs = rx[:,:,[1,5]]
    return np.where(keep[...,None],(pred-obs)/[.0006,.08],0.)


def history(rx, p):
    u = rx[:,:,0]
    _, end, tr = simulate(start(u),p,u[:,None],trace=True)
    return end[:,0], tr[:,0], residual(rx,tr[:,0])


def norm(r):
    return (np.sqrt(1+(r/3)**2)-1).mean((1,2))


def catalog(tag):
    if tag=="grid27":
        a = np.tile(P0,(27,1))
        a[:,[4,5,3]] = list(product([.0036,.00534,.00708],[125,215,305],[2.25,2.55,2.85]))
        return a
    if tag=="dense36":
        a = np.tile(P0,(36,1))
        for i,c in enumerate([0,1,2,3,4,5,6,10,15]):
            a[i*4:i*4+4,c] *= [.6,.8,1.2,1.4] if c!=10 else [.2,.4,.6,.8]
        return a
    if tag=="cross36":
        a = np.tile(P0,(36,1))
        a[:,[0,7,9]] = list(product([18.,28.,38.],[1,2,3,4],[0,1,2]))
        return a
    # Eight allowed structures at each of four delays. Multiple continuous proposals.
    modes = [(0,0),(1,0),(1,1),(1,2),(1,3),(2,0),(2,2),(2,3)]
    k = 3 if tag == "known" else 1
    a = np.tile(P0,(32*k,1))
    a[:,7:10] = [[d,m,w] for d in range(1,5) for m,w in modes]*k
    if k>1:
        g = np.random.default_rng(111218)
        x = a[32:]
        x[:,:4] *= g.uniform(.6,1.4,(64,4))
        x[:,4] *= g.uniform(.55,1.45,64)
        x[:,5] = g.uniform(110,320,64)
        x[:,6] *= g.uniform(0,3,64)
        x[:,10] = g.choice([.22,.45,1],64)
        x[:,11] = g.choice([5.,12.,1e4],64)
        x[:,12] = g.choice([1250.,5000.,1e8],64)
        x[:,13] = g.uniform(-.3,.3,64)
        x[:,14] = g.uniform(0,.06,64)
        x[:,15] = g.uniform(.6,1.4,64)
    return a


def select(rx, tag, count=1):
    n = len(rx)
    bank = catalog(tag)
    score = []
    for p in bank:
        r = history(rx, np.tile(p,(n,1)))[2]
        score.append(norm(r))
    ids = np.argsort(np.stack(score,1),axis=1,kind="stable")[:,:count]
    return bank[ids].reshape(n*count,16)


def refine(rx, p):
    # Two bounded pattern searches on the leading structure(s).
    p = p.copy()
    score = norm(history(rx,p)[2])
    for step in (.22, .09):
        for c,lo,hi in [(0,16.8,39.2),(4,.0033,.0087),(3,1.701,3.969),
                        (1,.39,.91),(5,110,320),(10,.22,1.),(15,.6,1.4)]:
            origin = p[:,c].copy()
            best = origin.copy()
            for direction in (-1,1):
                p[:,c] = np.clip(origin+direction*step*P0[c],lo,hi)
                err = norm(history(rx,p)[2])
                keep = err<score
                best[keep] = p[keep,c]
                score = np.minimum(err,score)
            p[:,c] = best
    return p


def mhe(rx, p):
    # Robust moving-window least squares for six initial state offsets.
    u = rx[:,:,0]
    _, left, _ = simulate(start(u),p,u[:,None,:-64])
    left = left[:,0]
    scale = np.array([.002,.3,.003,.4,.2,.12])
    stamp = np.arange(64)-np.rint(1000*rx[:,-64:,3]).astype(int)
    keep = (stamp>=0) & (rx[:,-64:,4]==0)

    def run(s):
        _, end, tr = simulate(s,p,u[:,None,-64:],trace=True)
        pred = tr[np.arange(len(s))[:,None],0,stamp.clip(0),:2]
        r = (pred-rx[:,-64:,[1,5]])/[.0006,.08]
        return np.where(keep[...,None],r,0.).reshape(len(s),-1), end[:,0]

    for _ in range(2):
        r, _ = run(left)
        cols = []
        for c, s in enumerate(scale):
            tmp = left.copy()
            tmp[:,c] += s*.002
            cols.append((run(tmp)[0]-r)/.002)
        A = np.stack(cols,2)
        At = (A/np.sqrt(1+(r[:,:,None]/3)**2)).transpose(0,2,1)
        dz = np.linalg.solve(At@A+1.5*np.eye(6),At@r[:,:,None])[:,:,0]
        left[:,:6] -= np.clip(dz,-1.5,1.5)*scale
    return run(left)[1]


def at_style(rx):
    # Single-axis integrated momentum proxy. Reflected inertia and directional
    # friction from telemetry, using 12 ms intervals and no measured future.
    v = rx[:,:,2].reshape(len(rx),20,12).mean(2)
    impulse = .5994*.012*rx[:,:,5].reshape(len(rx),20,12).mean(2)
    A = np.stack([.006*np.diff(v,axis=1), .012*.08*np.tanh(v[:,1:]/.15),
                  .012*.08*np.abs(np.tanh(v[:,1:]/.15))],axis=-1)
    At = A.transpose(0,2,1)
    reg = np.diag([.00004,.000005,.000005])
    rhs = At@impulse[:,1:,None]+reg@np.array([[1.1461],[1.],[0.]])
    z = np.linalg.solve(At@A+reg,rhs)[:,:,0]
    p = np.tile(P0,(len(rx),1))
    p[:,4] *= np.clip(z[:,0]-.1461,.55,1.45)
    p[:,15] = np.clip(z[:,1],.6,1.4)
    p[:,13] = np.clip(z[:,2]/p[:,15],-.3,.3)
    return p


def tape(rx, p, plan, gain):
    # A and B use identical scaled parameter axes at the same history origin.
    # Query support is the first sample of each 10 ms interval, never its end.
    s,h,r = history(rx,p)
    y,_,tr = simulate(s,p,plan,gain,True)
    z = tr[:,:,::10]
    f = np.stack([z[...,0]*10, z[...,1]/4, z[...,5]/8, (z[...,4]-abs(z[...,3]))/3,
                  z[...,6], (z[...,0]-z[...,2])*100, z[...,7]*5,z[...,8]/8], -1)
    past, future = [], []
    for axis in [0,3,4,15]:
        delta = P0[axis]*.002
        shifted = p.copy()
        shifted[:,axis] += delta
        c,_,res = history(rx,shifted)
        branch = simulate(c,shifted,plan,gain)[0]
        past.append((res-r)[:,-120:]/.002)
        future.append(1000*(branch-y)[:,:,::10]/.002)
    return dict(base=y, events=f, A=np.stack(past,-1), B=np.stack(future,-1),
                innovation=r[:,-120:], score=norm(r), state=s,
                parameters=p, sensor=tr[:,:,:,:2])


def block(rx, plan, gain):
    outputs = {}
    for name in ("grid27","dense36","cross36","G2","AT"):
        p = at_style(rx) if name=="AT" else select(rx,name)
        s = history(rx,p)[0]
        outputs[name] = simulate(s,p,plan,gain)[0]
        if name=="G2":
            fit = mhe(rx,p)
            outputs["G3"] = simulate(fit,p,plan,gain)[0]
            # Bounded observed current and position discrepancies adjust load
            # and friction once, then the model rolls forward autonomously.
            p4 = refine(rx,p)
            s4 = mhe(rx,p4)
            err = history(rx,p4)[2][:,-16:]
            s4[:,5] -= np.clip(.5994*.08*err[:,:,1].mean(1),-.15,.15)
            outputs["G4"] = simulate(s4,p4,plan,gain)[0]
    bank = select(rx,"known",8).reshape(len(rx),8,16)
    # Retain 8 and 4 for multiple-hypothesis controls and learned readout.
    bank[:,0] = refine(rx,bank[:,0])
    for k in range(8):
        if k<4:
            frozen = tape(rx,bank[:,k],plan,gain)
        else:
            s,h,r = history(rx,bank[:,k])
            y = simulate(s,bank[:,k],plan,gain)[0]
            frozen = dict(base=y, score=norm(r))
        for key, val in frozen.items():
            outputs.setdefault(key,[]).append(val)
    for key, vals in outputs.items():
        if isinstance(vals,list):
            outputs[key] = np.stack(vals,1)
    outputs["G0"] = outputs["base"][:,0]
    return {k:v.astype("f") for k,v in outputs.items()}


def prepare(name):
    inputs = load(name)
    dest = WORK/f"{name}_physics.npz"
    part = WORK/(name+"_blocks")
    part.mkdir(exist_ok=True)
    sig = dict(code=digest(Path(__file__)),data=digest(WORK/(name+".npz")),
               source=digest(Path(__file__).with_name("p11_family.py")))
    paths = []
    n = len(inputs["plan"])
    for i in range(0,n,128):
        path = part/f"{i:04}.npz"
        done = path.with_suffix(".done")
        paths.append(path)
        if done.is_file() and path.is_file() and json.loads(done.read_text()) == dict(sig,output=digest(path)):
            continue
        t = time.monotonic()
        result = block(*(inputs[k][i:i+128] for k in ("rx","plan","gain")))
        assert all(np.isfinite(x).all() for x in result.values())
        np.savez(path, **result)
        done.write_text(json.dumps(dict(sig,output=digest(path))))
        print(name,i+len(result["G0"]),"/",n, round(time.monotonic()-t,3),"s",flush=True)
    with np.load(paths[0]) as first:
        keys = first.files
    with dest.with_suffix(".tmp").open("wb") as f:
        files = [np.load(p) for p in paths]
        try:
            np.savez(f,**{k:np.concatenate([a[k] for a in files]) for k in keys})
        finally:
            for a in files:
                a.close()
    dest.with_suffix(".tmp").replace(dest)
    dest.with_suffix(".done").write_text(json.dumps(dict(sig,output=digest(dest))))
    print("finished",name,digest(dest),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits",nargs="+",choices=("pilot",*NAMES))
    for split in parser.parse_args().splits:
        prepare(split)
