"""P12B. Two paired preloads under independently delayed feedback, simulation only."""
import argparse
import csv
import json
from pathlib import Path
import os
import time
import numpy as np
from p11_family import H,P0,ROOT,SRC,receive,simulate,start,rms,digest
from p11_physics import refine,select,history
from p11_dag import record,locked,now

W = ROOT/"local/p12/gate"
FOLDS = dict(pilot=(0,64),dev=(0,1024),repeat=(1024,1536),cal=(1536,2048))
LAGS = (0,8,16,24)


def table(name,rows):
    path = ROOT/"results"/f"p12_{name}.csv"
    with path.open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})


def design(pid):
    assert 0<=pid<2048
    gen = np.random.default_rng([12121601,pid])
    task = 1+pid%4
    direction = gen.choice([-1,1])
    scale = gen.uniform(.032,.105)*direction
    turn = gen.uniform(68,130)
    t = np.arange(201)
    base = gen.uniform(-.025,.025)
    if task==1:
        ref = base+scale*.5*(1-np.cos(np.pi*np.minimum(1,t/turn)))
    elif task==4:
        ref = base+scale*np.sin(2*np.pi*t/200)
    else:
        phase = np.where(t<turn,t/turn,1+(t-turn)/(200-turn))
        ref = base+scale*.5*(1-np.cos(np.pi*phase))
    # The early probing signal is independent of the ordering of the final pair.
    u = np.full((2,H),base)
    u[:,24:92] += direction*gen.uniform(.015,.12)*np.sin(np.linspace(0,2*np.pi,68))
    if task==4:
        u[:,40:] = ref[:-1]
    if task==3:
        span = int(gen.choice([0,18,31,53]))
        if span:
            u[:,-24-span:-24] -= direction*gen.uniform(.08,.30)
    pulse = gen.uniform(.065,.29)*gen.choice([-1.,1.])
    u[:,-24:-10] += pulse*np.array([[1.],[-1.]])
    p = np.tile(P0,(4,1))
    p[:,:4] *= gen.uniform(.6,1.4,(4,4))
    p[:,4] *= gen.uniform(.55,1.45)
    p[:,5] = gen.uniform(110,320,4)
    p[:,6] *= gen.uniform(0,3,4)
    p[:,7] = gen.permutation([1,2,3,4])
    p[:,8] = [0,1,2,1]
    p[:,9] = [0,gen.choice([0,1]),gen.choice([0,2,3]),gen.choice([2,3])]
    p[:,10] = gen.choice([1.,.45,.22],4)
    p[:,11] = gen.choice([5.,12.,1e4],4)
    p[:,12] = gen.choice([1250.,5000.,1e8],4)
    p[:,13] = gen.uniform(-.3,.3,4)
    p[:,14] = gen.uniform(0,.06,4)
    p[:,15] = gen.uniform(.6,1.4,4)
    unit = gen.choice([.0001,.0005],4).repeat(2)
    known = gen.integers(2,size=4).repeat(2)
    return np.tile(u,(4,1)),p.repeat(2,0),unit,known,ref,gen.uniform(.027,.073),gen.permutation(3)


def menu(task,ref,scale,order,rx):
    t = np.arange(200)
    hold = t//17*17
    cmd = np.tile(ref[hold],(8,7,1))
    gain = np.zeros((8,7))
    if task==1:
        gain[:] = [0.,.2,.4,.6,.85,1.1,1.4]
    else:
        for i,slot in enumerate(order):
            k = (t-51*slot)//17
            envelope = np.where((k>=0)&(k<=2),1-.5*abs(k-1),0.)
            if task==4:
                # Previous cycle samples through index 176 are available even
                # with an extra 24 ms. Never use a packet after that boundary.
                j = np.minimum(hold,136)
                corr = envelope*np.clip(ref[j]-rx[:,40+j,1],-.095,.095)
            else:
                corr = scale*envelope
            cmd[:,2*i+1] += corr
            cmd[:,2*i+2] -= corr
    return cmd,gain


def make(ids):
    u,p,unit,known,ref,scale,order = map(np.stack,zip(*(design(int(j)) for j in ids)))
    u,p = u.reshape(-1,H),p.reshape(-1,16)
    _,x,tr = simulate(start(u),p,u[:,None],trace=True)
    x,tr = x[:,0],tr[:,0]
    rows,plans,gains = [],[],[]
    noise = [np.random.default_rng([12121601,int(j),9]) for j in ids]
    for i,pid in enumerate(ids):
        z = slice(8*i,8*i+8)
        h = receive(tr[z],u[z],unit[i],known[i],noise[i])
        plan,gain = menu(1+pid%4,ref[i],scale[i],order[i],h)
        rows.append(h)
        plans.append(plan)
        gains.append(gain)
    rx,plans,gains = map(np.concatenate,(rows,plans,gains))
    assert np.array_equal(plans[::2],plans[1::2])
    assert np.array_equal(u[::2,-10:],u[1::2,-10:])
    assert np.all((u[::2,:-10]!=u[1::2,:-10]).any(1))
    y = simulate(x,p,plans,gains)[0]
    check = simulate(x,p,plans[:,::-1],gains[:,::-1])[0]
    np.testing.assert_array_equal(y,check[:,::-1])
    changed = (plans!=plans[:,:1]) | (gains!=gains[:,:1])[:,:,None]
    k = np.where(changed.any(-1),changed.argmax(-1),200)
    assert ((y==y[:,:1])|(np.arange(200)>=(k+p[:,7,None])[:,:,None])).all()
    goal = ref[:,1:].repeat(8,0)
    aa = []
    for i,g in enumerate(noise):
        sl = slice(8*i,8*i+8)
        q = y[sl,0]
        noisy = q+g.uniform(-.35,.35,(2,8,1))*np.gradient(q,axis=1)+g.normal(0,.00008,(2,8,200))
        step = unit[i][:,None]
        aa.append(np.diff(rms(np.rint(noisy/step)*step-goal[sl]),axis=0)[0])
    return dict(parent=ids.repeat(8),rx=rx,plan=plans,gain=gains,ref=goal,
                y=y,aa=np.concatenate(aa),clip=abs(tr[:,:,3])>tr[:,:,4])


def delay(h,extra):
    # Transport time is known. If source time was unknown its age proxy remains
    # 2 ms before transport. Sent commands never move with the telemetry stream.
    out = h.copy()
    if extra:
        out[:,extra:,1:] = h[:,:-extra,1:]
        out[:,:extra,1:] = h[:,:1,1:]
        out[:,:,3] += extra*.001
        out[:,:extra,4] = 1
    assert np.array_equal(out[:,:,0],h[:,:,0])
    return out


def estimate(h,plan,gain):
    sel = select(h,"known")
    p = refine(h,sel)
    y = simulate(history(h,p)[0],p,plan,gain)[0]
    return y


def legacy_predict():
    import jax
    from p11_wide import rollout
    import mm_physics as dyn
    jax.config.update("jax_default_matmul_precision","highest")
    def one(h,plan,g):
        z = dyn.fixed(dyn.prepare(h)[0],h,wide=False)
        return rollout(z,h,plan,g)
    return jax.jit(jax.vmap(one))


def bundle(ids,legacy):
    d = make(ids)
    y,ref,plans,gains = (d[k] for k in ("y","ref","plan","gain"))
    costs = rms(y-ref[:,None])
    rows = []
    for lag in LAGS:
        h = delay(d["rx"],lag)
        a,b = h[::2,-10:],h[1::2,-10:]
        tol = np.zeros((len(a),1,8))
        for j,mul in ((1,2),(2,4000),(5,200)):
            tol[:,0,j] = mul*a[:,-1,6]
        strict = (a==b).all((1,2))
        close = (abs(a-b)<=tol+1e-12).all((1,2))
        if lag==24:
            assert strict.all()
        y0 = estimate(h,plans,gains)
        y1 = np.array(legacy(h[:,-120:,:6].astype("f"),plans.astype("f"),gains.astype("f")))
        assert np.isfinite(y0).all() and np.isfinite(y1).all()
        # Fixed-structure menu + full-history mechanism search are distinct.
        decision = lambda r:rms(r-ref[:,None]).argmin(1)
        regret = lambda r:costs[np.arange(len(y)),decision(r)]-costs.min(1)
        rows.append(np.stack([strict.repeat(2),close.repeat(2),regret(y0),regret(y1),
                              rms(y0-y).mean(1),rms(y1-y).mean(1)],1))
    return dict(parent=d["parent"],J=costs,aa=d["aa"],clip=d["clip"],
                lag=np.stack(rows,1),u=d["rx"][:,:,0],q=y[:,0],gain=gains,ref=ref,
                delta=rms((y[::2,1:]-y[::2,:1])-(y[1::2,1:]-y[1::2,:1])).mean(1))


def fingerprint():
    return {f.name:digest(f) for f in [Path(__file__),SRC,*[Path(__file__).with_name(k+".py")
            for k in ("p11_family","p11_physics","p11_wide","joint_dynamics","mm_physics")]]}


def collect(fold):
    start_id,stop = FOLDS[fold]
    chunks = []
    for first in range(start_id,stop,32):
        f = W/f"part_{first}.npz"
        m = json.loads(f.with_suffix(".done").read_text())
        assert m["code"]==fingerprint() and m["sha"]==digest(f) and m["exit"]==0
        with np.load(f) as data:
            chunks.append({k:data[k] for k in data.files})
    out = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    assert np.array_equal(out["parent"],np.arange(start_id,stop).repeat(8))
    return out


def main(fold):
    import jax
    assert fold in ("pilot","dev","repeat")
    version = fingerprint()
    a,b = FOLDS[fold]
    print("P12B",fold,jax.__version__,np.__version__,jax.devices(),flush=True)
    legacy = legacy_predict()
    with locked(W):
        for first in range(a,b,32):
            f = W/f"part_{first}.npz"
            mark = f.with_suffix(".done")
            if mark.exists():
                m = json.loads(mark.read_text())
                assert m["code"]==version and m["sha"]==digest(f) and m["exit"]==0
                continue
            record(W/"heartbeat.json",dict(stage=fold,start=first,updated=now()))
            result = bundle(np.arange(first,first+32),legacy)
            np.savez(f,**result)
            record(mark,dict(code=version,sha=digest(f),exit=0,first=first,parents=32,
                             version=[jax.__version__,np.__version__],hardware=False))
            print("done",first+32,flush=True)
        collect(fold)
        record(W/(fold+".json"),dict(status="complete",code=version,parents=b-a,updated=now()))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold",choices=("pilot","dev","repeat"))
    main(parser.parse_args().fold)
