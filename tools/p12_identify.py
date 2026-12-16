"""History-only calibration. A uniform command redesign and a robust local solver."""
import argparse
import json
from pathlib import Path

import numpy as np

from p11_family import H,ROOT,P0,start,simulate,receive,rms,digest
from p11_physics import select,norm,history,refine
from p11_dag import locked,record,now
from p12_gate import design,menu,delay,legacy_predict,FOLDS,fingerprint,collect

OUT = ROOT/"local/p12/identify"
AXES = np.array([0,1,2,3,4,5,6,10,13,15])
SCALE = np.array([5.,.16,25.,.65,.0016,75.,.0006,.20,.18,.25])
LOW = np.array([16.8,.39,51.,1.701,.0033,110.,0.,.16,-.30,.60])
HIGH = np.array([39.2,.91,119.,3.969,.0087,320.,.0018,1.,.30,1.4])


def improve(h,p,steps=6):
    # Coordinates are physical parameters. Do not estimate or substitute hidden labels.
    initial = p[:,AXES].copy()
    p = p.copy()
    initial = np.clip(initial,LOW,HIGH)
    p[:,AXES] = initial
    damping = np.full(len(h),1.5)
    def run(q):
        return history(h,q)[2].reshape(len(h),-1)
    r = run(p)
    for _ in range(steps):
        cols = []
        eps = .002
        for col,(axis,sd) in enumerate(zip(AXES,SCALE)):
            alt = p.copy()
            direction = np.where(alt[:,axis]+sd*eps>HIGH[col],-1.,1.)
            alt[:,axis] += direction*sd*eps
            cols.append((run(alt)-r)/(eps*direction[:,None]))
        A = np.stack(cols,-1)
        current = (p[:,AXES]-initial)/SCALE
        weight = 1/np.sqrt(1+(r/3)**2)
        At = (A*weight[:,:,None]).transpose(0,2,1)
        hess = At@A
        diagonal = np.arange(len(AXES))
        hess[:,diagonal,diagonal] += 1 + damping[:,None]*(1+.02*hess[:,diagonal,diagonal])
        grad = (At@r[:,:,None])[:,:,0]+current
        delta = -np.linalg.solve(hess,grad[:,:,None])[:,:,0]
        q = p.copy()
        q[:,AXES] = np.clip(p[:,AXES]+SCALE*np.tanh(delta),LOW,HIGH)
        t = run(q)
        def cost(err,pr):
            return (np.sqrt(1+(err/3)**2)-1).sum(1)*9 + .5*(((pr[:,AXES]-initial)/SCALE)**2).sum(1)
        ok = cost(t,q)<cost(r,p)
        p[ok],r[ok] = q[ok],t[ok]
        damping = np.clip(damping*np.where(ok,.35,4),.01,100.)
    return p


def data(ids,probe):
    u,p,unit,clock,ref,amp,order = map(np.stack,zip(*(design(int(j)) for j in ids)))
    if probe:
        # Signed asymmetric calibration before the paired intervention.
        # The same fixed schedule for all four firmware types and both members.
        for k,pid in enumerate(ids):
            sign = (1-2*((pid//4)%2))
            ticks = np.arange(H)
            q0 = u[k,0,0]
            if pid%4==3:
                wave = np.repeat([0.,.18,-.18,.09,0.],8)
            else:
                wave = np.repeat([0.,.12,-.17,-.08,.21,-.22,.08,.04,-.12,.06,0.,0.],12)
            u[k,:,:len(wave)] = q0+sign*wave
    u,p = u.reshape(-1,H),p.reshape(-1,16)
    _,s,z = simulate(start(u),p,u[:,None],trace=True)
    s,z = s[:,0],z[:,0]
    rx,plans,gains,noise = [],[],[],[]
    for i,j in enumerate(ids):
        sl = slice(8*i,8*i+8)
        g = np.random.default_rng([12121601,int(j),9])
        h = receive(z[sl],u[sl],unit[i],clock[i],g)
        cmd,feedback = menu(1+j%4,ref[i],amp[i],order[i],h)
        rx.append(h)
        plans.append(cmd)
        gains.append(feedback)
        noise.append(g)
    rx,plans,gains = map(np.concatenate,(rx,plans,gains))
    assert (plans[::2]==plans[1::2]).all()
    y = simulate(s,p,plans,gains)[0]
    goal = ref[:,1:].repeat(8,0)
    aa = []
    for i,g in enumerate(noise):
        sl = slice(8*i,8*i+8)
        q = y[sl,0]
        noisy = q+g.uniform(-.35,.35,(2,8,1))*np.gradient(q,axis=1)+g.normal(0,.00008,(2,8,200))
        tick = unit[i][:,None]
        aa.append(np.diff(rms(np.rint(noisy/tick)*tick-goal[sl]),axis=0)[0])
    return dict(rx=rx,plan=plans,gain=gains,ref=goal),dict(parent=ids.repeat(8),y=y,aa=np.concatenate(aa),
                              J=rms(y-goal[:,None]),clip=abs(z[:,:,3])>z[:,:,4])


def solve(h,plan,gain,goal,legacy):
    n = len(h)
    bank = select(h,"known",8)
    bank[::8] = refine(h,bank[::8])
    def roll(p,count):
        dup = lambda a:np.repeat(a,count,0)
        x,_,res = history(dup(h),p)
        y = simulate(x,p,dup(plan),dup(gain))[0].reshape(n,count,7,-1)
        score = norm(res).reshape(n,count)
        return y,score
    y,e = roll(bank,8)
    p4 = improve(np.repeat(h,4,0),bank.reshape(n,8,-1)[:,:4].reshape(n*4,-1))
    yy,ee = roll(p4,4)
    results = {}
    old = np.asarray(legacy(h[:,-120:,:6].astype("f"),plan.astype("f"),gain.astype("f")))
    assert np.isfinite(old).all()
    for name,z,score in (("G1",old[:,None],np.zeros((n,1))),("G0",y[:,:1],e[:,:1]),
                         ("cost8",y,e),("GN4",yy,ee),("GN1",yy[:,:1],ee[:,:1])):
        w = 1/(1+10*score)
        w /= w.sum(1,keepdims=True)
        cost = rms(z-goal[:,None,None,:])
        results[name] = dict(action=(w[:,:,None]*cost).sum(1).argmin(1),fit=(w*score).sum(1),
                             y=(w[:,:,None,None]*z).sum(1),spread=cost.std(1).mean(1))
    return results


def evaluate(ids,probe,legacy):
    raw,labels = data(ids,probe)
    out = {k:labels[k] for k in ("parent","J","aa","clip")}
    for lag in (0,16,24):
        h = delay(raw["rx"],lag)
        d = solve(h,raw["plan"],raw["gain"],raw["ref"],legacy)
        for name,pred in d.items():
            error = pred["y"]-labels["y"]
            out[f"{name}_{lag}"] = np.stack([pred["action"],pred["fit"],pred["spread"],rms(error).mean(1),
                                             rms(error[:,1:]-error[:,:1]).mean(1)],1)
        a,b = h[::2,-10:],h[1::2,-10:]
        tol = np.zeros((len(a),1,8))
        for j,mul in ((1,2),(2,4000),(5,200)):
            tol[:,0,j] = mul*a[:,-1,6]
        out[f"match_{lag}"] = np.stack([(a==b).all((1,2)),(abs(a-b)<=tol+1e-12).all((1,2))],1)
    return out


def sig():
    return {**fingerprint(),"identify":digest(Path(__file__))}


def main(fold,probe):
    import jax
    path = OUT/("excited" if probe else "original")
    print("identify",fold,probe,jax.devices(),flush=True)
    legacy = legacy_predict()
    a,b = FOLDS[fold]
    with locked(path):
        for begin in range(a,b,32):
            f = path/f"{begin:04}.npz"
            flag = f.with_suffix(".done")
            if flag.exists():
                assert json.loads(flag.read_text())==dict(code=sig(),digest=digest(f),exit=0)
                continue
            record(path/"heartbeat.json",dict(start=begin,fold=fold,updated=now()))
            payload = evaluate(np.arange(begin,begin+32),probe,legacy)
            if not probe:
                from p12_gate import W
                with np.load(W/f"part_{begin}.npz") as prev:
                    np.testing.assert_array_equal(prev["J"],payload["J"])
                    for k,lag in enumerate((0,16,24)):
                        m = prev["lag"][:,[0,2,3][k]]
                        for i,name in enumerate(("G0","G1")):
                            action = payload[f"{name}_{lag}"][:,0].astype(int)
                            j = prev["J"]
                            np.testing.assert_allclose(j[np.arange(len(j)),action]-j.min(1),m[:,2+i])
            np.savez(f,**payload)
            record(flag,dict(code=sig(),digest=digest(f),exit=0))
            print("finished",begin+32,flush=True)
        record(path/f"{fold}.done",dict(code=sig(),start=a,stop=b,exit=0))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("fold",choices=["pilot","dev","repeat"])
    cli.add_argument("--excited",action="store_true")
    args = cli.parse_args()
    main(args.fold,args.excited)
