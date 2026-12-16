"""P13B. Continuous, fresh-feedback duty histories. Synthetic motor, no device I/O."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from p11_family import ROOT, SRC, P0, start, simulate, receive, digest, rms
from p11_dag import record, now, locked
from p11_physics import history,select,refine,norm
from p12_identify import improve
from p12_gate import legacy_predict

W = ROOT/"local/p13/duty"
ROOT_SEED = 13121601
FOLDS = dict(pilot=(0,32),dev=(0,512),repeat=(512,1024))
MODES = ("off","native","stress")
BURN = 8000
REST = 3600


def table(name,rows):
    with (ROOT/"results"/f"p13_{name}.csv").open("w",encoding="utf8",newline="") as f:
        fmt = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        fmt.writeheader()
        for row in rows:
            fmt.writerow({k:format(v,".11g") if isinstance(v,(float,np.floating)) else v for k,v in row.items()})


def seed_design(pid):
    if not 0<=pid<1024:
        raise ValueError("development families only")
    g = np.random.default_rng([ROOT_SEED,pid])
    s = g.choice([-1,1])
    task = pid%4+1
    t = np.arange(201)
    span = g.uniform(52.,139.)
    amp = s*g.uniform(.075,.230)
    if task==4:
        ref = amp*np.sin(2*np.pi*t/200)
    else:
        phase = np.where(t<span,t/span,1+(t-span)/(200-span))
        if task==1 and g.random()<.5:
            phase = np.minimum(t/span,1.)
        ref = amp*(1.-np.cos(np.pi*phase))*.5
    if task==4:
        pre = np.r_[np.repeat([0.,.16,-.16,0.],10),ref[:-1]]
    else:
        pre = np.repeat([0.,.10,-.14,.20,-.18,.06,.16,-.12,.05,0.,0.,0.],20)*s
    # No state resets. A slow taper and a long rest follow the two motor duties.
    k = np.arange(BURN)*.001
    env = np.minimum(1.,np.minimum(k,k[-1]-k)/.30)
    carrier = env*np.sin(2*np.pi*g.uniform(5.,11.)*k)
    pair = np.stack([carrier*g.uniform(.015,.045),carrier*g.uniform(.22,.32)])
    if g.integers(2):
        pair = pair[::-1]
    u = np.concatenate([np.tile(pre,(2,1)),pair,np.zeros((2,REST))],axis=1)
    p = np.tile(P0,(4,1))
    p[:,:4] *= g.uniform(.6,1.4,(4,4))
    p[:,4] *= g.uniform(.55,1.45)
    p[:,5] = g.uniform(110,320,4)
    p[:,6] *= g.uniform(0,3,4)
    p[:,7] = g.permutation([1,2,3,4])
    p[:,8] = [0,1,2,1]
    p[:,9] = [0,g.choice([0,1]),g.choice([0,2,3]),g.choice([2,3])]
    p[:,10] = g.choice([1.,.45,.22],4)
    p[:,11] = g.choice([5.,12.,1e4],4)
    p[:,12] = g.choice([1250.,5000.,1e8],4)
    p[:,13] = g.uniform(-.3,.3,4)
    p[:,14] = g.uniform(0,.06,4)
    p[:,15] = g.uniform(.6,1.4,4)
    step = g.choice([.0001,.0005],4).repeat(2)
    clock = g.integers(2,size=4).repeat(2)
    return np.tile(u,(4,1)),p.repeat(2,0),step,clock,ref,g.uniform(.03,.12),g.permutation(3)


def menu(task,r,amp,order,first):
    k = np.arange(200)//17
    tick = 17*k
    plan = np.tile(r[tick],(8,7,1))
    gain = np.zeros((8,7))
    if task==1:
        gain[:] = [0.,.2,.4,.6,.85,1.1,1.4]
    else:
        if task==3:
            # All branches share the same first 34 ms of overdrive.
            plan[:,:,:34] += np.sign(r[34])*.21
        for i,slot in enumerate(order):
            j = k-3*slot-(2 if task==3 else 0)
            shape = np.where((j>=0)&(j<=2),1-.5*abs(j-1),0.)
            if task==4:
                correction = np.clip(r[tick]-first[:,40+tick,1],-.14,.14)*shape
            else:
                correction = amp*shape
            plan[:,1+2*i] += correction
            plan[:,2+2*i] -= correction
    return plan,gain


def run_source(ids,mode):
    us,p,units,clock,ref,amplitude,order = map(np.stack,zip(*(seed_design(int(i)) for i in ids)))
    h = us.shape[-1]
    u = us.reshape(-1,h)
    p = p.reshape(-1,16)
    if mode!="native":
        p[:,14] = 0. if mode=="off" else .32
    _,end,tr = simulate(start(u),p,u[:,None],trace=True)
    end,tr = end[:,0],tr[:,0]
    plan,gains,rx,aa = [],[],[],[]
    for i,pid in enumerate(ids):
        sl = slice(i*8,i*8+8)
        g = np.random.default_rng([ROOT_SEED,int(pid),13])
        a = receive(tr[sl],u[sl],units[i],clock[i],g)
        z,b = menu(1+pid%4,ref[i],amplitude[i],order[i],a[:,:240])
        plan.append(z)
        gains.append(b)
        rx.append(a)
        aa.append((g.uniform(-.35,.35,(2,8,1)),g.normal(0,.00008,(2,8,200))))
    rx,plan,gains = map(np.concatenate,(rx,plan,gains))
    assert np.array_equal(plan[::2],plan[1::2]) and np.array_equal(gains[::2],gains[1::2])
    assert (rx[::2,:-10]!=rx[1::2,:-10]).any((1,2)).all()
    assert np.all((rx[:,-10:,3]<=.003001)&(rx[:,-10:,3]>=.000999))
    assert (rx[:,-10:,4]==0).sum(1).min()>=2
    y,_,future = simulate(end,p,plan,gains,True)
    # Continuous rerun and common-prefix checks, including the release task.
    np.testing.assert_array_equal(simulate(end,p,plan[:,::-1],gains[:,::-1])[0][:,::-1],y)
    t3 = np.repeat(ids%4==2,8)
    assert (y[t3,:,:35]==y[t3,:1,:35]).all()
    goal = ref[:,1:].repeat(8,0)
    dt,eps = (np.concatenate(b,axis=1) for b in zip(*aa))
    q = y[:,0]
    noisy = q+dt*np.gradient(q,axis=1)+eps
    unit = units.reshape(-1,1)
    delta = np.diff(rms(np.rint(noisy/unit)*unit-goal),axis=0)[0]
    condition = dict(parent=ids.repeat(8),J=rms(y-goal[:,None]),aa=delta,
              heat=end[:,8],torque_limit=future[:,0,0,4],
              stress=(abs(future[:,:,:34,3])>future[:,:,:34,4]).any((1,2)),
              fresh=(rx[:,-10:,4]==0).sum(1),max_abs=np.abs(y).max((1,2)))
    return (rx,plan,gains,goal),condition


def observe(rx,plans,gains,goal,mode,legacy):
    # G1 receives the same final packets. G0 uses a prior calibration segment
    # shared by both histories and estimates thermal dose from past current.
    early = rx[::2,:240]
    assert np.array_equal(early,rx[1::2,:240])
    p = select(early,"known",4)
    p[::4] = refine(early,p[::4])
    p = improve(early.repeat(4,0),p,steps=4)
    _,_,res = history(early.repeat(4,0),p)
    score = norm(res).reshape(len(early),4)
    w = 1/(1+10*score)
    w = (w/w.sum(1,keepdims=True)).repeat(2,0)
    p = p.reshape(-1,4,16).repeat(2,0).reshape(-1,16)
    p[:,14] = dict(native=.03,off=0.,stress=.32)[mode]
    latest = rx[:,-1,1]
    current = rx[:,-32:,5].mean(1)
    heat = np.zeros(len(rx))
    for k in range(rx.shape[1]):
        # Causal zero-order hold of current between arrivals, including repeats.
        heat += .001*(.2975*rx[:,k,5]**2-.45*heat)/12.
    state = start(rx[:,-1:,0])
    state[:,0] = latest
    state[:,2] = latest
    state[:,4] = current
    state[:,5] = np.clip(.5994*current+28*latest,-.4,.4)
    state[:,9] = np.clip(.5994*current,-.12,.12)
    state[:,15] = latest
    out = dict()
    for k,temp in (("GN4",heat),("cold",np.zeros_like(heat))):
        state[:,8] = temp
        y = simulate(state.repeat(4,0),p,plans.repeat(4,0),gains.repeat(4,0))[0]
        cost = rms(y.reshape(len(rx),4,7,200)-goal[:,None,None])
        out[k] = (w[:,:,None]*cost).sum(1).argmin(1)
    old = np.asarray(legacy(rx[:,-120:,:6].astype("f"),plans.astype("f"),gains.astype("f")))
    assert np.isfinite(old).all()
    out["G1"] = rms(old-goal[:,None]).argmin(1)
    out["estimate"] = heat
    return out


def compute(ids,mode,legacy):
    inputs,stats = run_source(ids,mode)
    rx = inputs[0]
    a,b = rx[::2,-10:],rx[1::2,-10:]
    tol = np.zeros((len(a),1,8))
    for j,m in ((1,2),(2,4000),(5,200)):
        tol[:,0,j] = m*a[:,-1,6]
    stats["match"] = np.stack([(a==b).all((1,2)),(abs(a-b)<=tol+1e-12).all((1,2))],1)
    stats.update(observe(*inputs,mode,legacy))
    return stats


def signature():
    return {k:digest(Path(__file__).with_name(k)) for k in ("p13_duty.py","p12_identify.py",
                      "p11_step.cpp","p11_family.py","p11_physics.py","p11_wide.py","mm_physics.py","joint_dynamics.py")}


def run(fold,mode):
    path = W/mode
    a,b = FOLDS[fold]
    legacy = legacy_predict()
    with locked(path):
        for i in range(a,b,16):
            f = path/f"{i}.npz"
            done = f.with_suffix(".done")
            if done.exists():
                assert json.loads(done.read_text())==dict(code=signature(),mode=mode,sha=digest(f),exit=0)
                continue
            record(path/"heartbeat.json",dict(fold=fold,first=i,updated=now(),hardware=False))
            out = compute(np.arange(i,i+16),mode,legacy)
            np.savez(f,**out)
            record(done,dict(code=signature(),mode=mode,sha=digest(f),exit=0))
            print(mode,i+16,flush=True)
        record(path/f"{fold}.done",dict(first=a,stop=b,code=signature(),mode=mode,exit=0))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("fold",choices=FOLDS)
    cli.add_argument("mode",choices=(*MODES,"all"))
    args = cli.parse_args()
    for m in (MODES if args.mode=="all" else [args.mode]):
        run(args.fold,m)
