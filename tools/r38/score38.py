"""Post-lock RK4 execution, per-parent score and multiplicity-controlled summaries."""
from collections import defaultdict
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.stats import t as student
from core38 import D, P1, SPEC, checked, write, read, save, load, sha, signed, physical, raw
import plant38 as ref
import laws37 as law
from predict38 import MODELS, PRE, PAIRS, HELD, file, SCORE

MEASURES = ("q_mrad","shaft_Nm","interaction_q_mrad","interaction_shaft_Nm")
POLICY = ("feedback_q_mrad","feedback_shaft_Nm","cost_mrad")
OPPONENTS = ("plain","direct","gru","equal","full")
SIG = PRE/"locked.json"


def freeze():
    inventory = {}
    for name,seed in PAIRS:
        p = PRE/f"{name}_{seed}.json"
        m = read(p)
        assert m["laws"]==[list(x) for x in HELD]
        assert set(m["files"])==set(P1)
        for tag in P1:
            assert m["files"][tag]==sha(file(name,seed,tag))
            assert m["inputs"][tag]==[sha(raw(tag)),sha(physical(tag))]
        inventory[p.stem] = sha(p)
    write(SIG,dict(predictors=inventory,files=len(P1)*len(inventory)))
    print("locked",len(inventory),len(inventory)*len(P1))


def policy(tag):
    assert tag in P1 and len(read(SIG)["predictors"])==len(PAIRS)
    v = checked(tag)
    h = checked(tag,"teacher")
    refq = v["ref"].astype("d")
    n,k = len(refq),len(HELD)
    x,z = [np.repeat(h[key],k,axis=0)for key in ("x","z")]
    previous = np.repeat(v["cmd"][:,-1:],k,axis=1)
    obs = np.repeat(v["packet"][:,-1:],k,axis=1)
    mem = np.zeros_like(previous)
    seq,dense = [],[]
    for j in range(50):
        issued = np.zeros_like(previous)
        for i,model in enumerate(HELD):
            issued[:,i],mem[:,i] = law.reference_action(model,obs[:,i],refq[:,j],mem[:,i],previous[:,i])
        x,y,quad = ref.simulate(z,issued.reshape(-1,1),x,previous.reshape(-1),SPEC[tag][2]+j,4,True)
        r = y[:,0].reshape(n,k,10)
        seq.append(np.concatenate([issued[...,None],r[...,:6]],-1))
        dense.append(quad[:,0].reshape(n,k,6))
        obs = ref.ref.receive(r,h["noise"][:,None,j])
        previous = issued
    f = SCORE/f"actual_{tag}.npz"
    save(f,sequence=np.stack(seq,2),grid=np.stack(dense,2))
    write(f.with_suffix(".json"),dict(sha=sha(f),lock=sha(SIG),source=signed(__file__,ref.__file__,law.__file__),
                                      visible=sha(raw(tag)),target=sha(raw(tag,"teacher"))))


def rms(x, dims=-1):
    return np.sqrt(np.square(x).mean(dims))


def pair(x):
    return .5*(x[::2]+x[1::2])


def action(x):
    return x[:,1:]-x[:,:1]


def inter(x):
    d = action(x)
    return d[1::2]-d[::2]


def measures(pred, target, actual, reference, ext):
    out = {}
    for idx,key,factor in [(3,"q_mrad",1000.),(4,"shaft_Nm",1.),(5,"current_A",1.),
                           (2,"packet_current_A",1.),(0,"drive_mrad",1000.),(1,"speed_rad_s",1.)]:
        a,b = pred["open"][...,idx].astype("d")*factor, target[...,idx].astype("d")*factor
        err = a-b
        out[key] = pair(rms(err,(1,2)))
        out["effect_"+key] = pair(rms(action(err),(1,2)))
        out["interaction_"+key] = rms(inter(err),(1,2))
        out["zero_"+key] = rms(inter(b),(1,2))
        out["estimated_"+key] = rms(inter(a),(1,2))
        if idx in (3,4,5):
            for j in (1,2,4,6):
                out[f"h{20*j}_"+key] = pair(rms(err[:,:,:j],(1,2)))
            v = (pred["sequence"][...,idx+1]-actual["sequence"][...,idx+1])*factor
            out["feedback_"+key] = pair(rms(v).mean(1))
            out["feedback_effect_"+key] = pair(rms(action(v)).mean(1))
    if "external" in pred:
        est = pred["external"].astype("d")
        out["external_Nm"] = pair(abs(est-ext))
        out["external_base_Nm"] = abs(est[::2]-ext[::2])
        out["external_changed_Nm"] = abs(est[1::2]-ext[1::2])
        out["external_change_Nm"] = abs((est[1::2]-est[::2])-(ext[1::2]-ext[::2]))
        out["external_sign"] = (np.sign(est[1::2])==np.sign(ext[1::2])).astype(float)
        out["external_zero_Nm"] = pair(abs(ext))
    y,grid = actual["sequence"],actual["grid"]
    np.testing.assert_allclose(pred["sequence"][:,:,0,0],y[:,:,0,0],rtol=1.e-6,atol=1.e-6)
    q,s,i = y[...,4],y[...,5],y[...,6]
    cost = np.stack([rms(q-reference[:,None])*1000.,abs(i).max(-1),rms(i),abs(s).max(-1),rms(s)],-1)
    peak = np.stack((grid[...,0].max(-1),np.sqrt(grid[...,1].mean(-1)),
                     grid[...,2].max(-1),np.sqrt(grid[...,3].mean(-1))),-1)
    exp = pred["expected"].astype("d")
    for j,title in enumerate(("cost_mrad","peak_A","rms_A","peak_Nm","rms_Nm")):
        out[title] = pair(abs(exp[...,j]-cost[...,j]).mean(1))
    ok = ((exp[:,:,1:]-exp[:,:1,1:])<=1e-7).all(-1)
    chosen = np.where(ok,exp[:,:,0],np.inf).argmin(1)
    sel = np.arange(len(q)),chosen
    gain = cost[:,0,0]-cost[sel][:,0]
    worse = ((peak[sel]-peak[:,0])>1e-7).any(1)
    out["law_gain_mrad"] = pair(gain)
    out["law_switch"] = pair((chosen!=0).astype(float))
    out["law_viol"] = pair(worse.astype(float))
    out["unconstrained_regret_mrad"] = pair(cost[np.arange(len(q)),exp[:,:,0].argmin(1),0]-cost[:,:,0].min(1))
    return out


def table(key, rows):
    with (SCORE/key).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compare(rows, tag, baseline, key, a, b, family, series):
    d = b-a
    n = len(d)
    margin = student.ppf(1.-.025/family,n-1)*d.std(ddof=1)/np.sqrt(n)
    rows.append(dict(group=tag,reference=baseline,metric=key,parents=n,family=family,
                     joint=a.mean(),other=b.mean(),gain=d.mean(),low=d.mean()-margin,high=d.mean()+margin,
                     positive=int(d.mean()-margin>0),negative=int(d.mean()+margin<0),
                     wins=int((d>1.e-9).sum()),losses=int((d< -1.e-9).sum()),
                     worst_5pct=np.sort(d)[:int(np.ceil(n*.05))].mean(),
                     seed1=series[0],seed2=series[1],seed3=series[2]))


def score():
    totals,primary,zero,additional,seeds = [],[],[],[],[]
    locked = read(SIG)["predictors"]
    for tag in P1:
        h = checked(tag,"teacher",("truth","z"))
        target = checked(tag,"visible",("ref",))["ref"].astype("d")
        f = SCORE/f"actual_{tag}.npz"
        meta = read(f.with_suffix(".json"))
        assert sha(SIG)==meta["lock"] and sha(f)==meta["sha"] and sha(raw(tag,"teacher"))==meta["target"]
        actual = load(f)
        ext = np.where(h["z"][:,16]<SPEC[tag][2],h["z"][:,23],0.)
        raw_values = defaultdict(list)
        for method,seed in PAIRS:
            p = PRE/f"{method}_{seed}.json"
            assert sha(p)==locked[p.stem] and sha(file(method,seed,tag))==read(p)["files"][tag]
            vals = measures(load(file(method,seed,tag)),h["truth"],actual,target,ext)
            assert all(len(x)==SPEC[tag][1] and np.isfinite(x).all()for x in vals.values())
            raw_values[method].append(vals)
            seeds.append(dict(group=tag,method=method,seed=seed,**{k:vals[k].mean()for k in (*MEASURES,*POLICY)}))
        means = {m:{k:np.stack([v[k]for v in rows]).mean(0) for k in rows[0]} for m,rows in raw_values.items()}
        for method,v in means.items():
            den = 2*len(raw_values[method])*SPEC[tag][1]
            num = int(round(v["law_switch"].mean()*den))
            bad = int(round(v["law_viol"].mean()*den))
            assert bad<=num
            totals.append(dict(group=tag,method=method,parents=SPEC[tag][1],seeds=len(raw_values[method]),
                               records=den,switches=num,grid_increase=bad,
                               conditional=(bad/num if num else ""),**{k:(v[k].mean()if k in v and not
                               (k=="external_sign" and tag not in ("external","external_mix")) else "")
                               for k in means["joint"]}))
            if method=="joint":
                continue
            for k in (*MEASURES,*POLICY,"current_A","effect_q_mrad","effect_shaft_Nm","external_Nm"):
                if k not in v:
                    continue
                isprimary = method in OPPONENTS and k in (*MEASURES,*POLICY)
                target_rows = primary if isprimary else additional
                family = (160 if k in MEASURES else 120) if isprimary else 880
                sr = [(raw_values[method][j%len(raw_values[method])][k]-r[k]).mean()
                      for j,r in enumerate(raw_values["joint"])]
                compare(target_rows,tag,method,k,means["joint"][k],v[k],family,sr)
        if tag in ("move","long","inertia"):
            for k in ("q_mrad","shaft_Nm"):
                ik,zk = "interaction_"+k,"zero_"+k
                sr = [(r[zk]-r[ik]).mean() for r in raw_values["joint"]]
                compare(zero,tag,"zero",ik,means["joint"][ik],means["joint"][zk],6,sr)
        print(tag,len(primary),flush=True)
    assert len(primary)==280 and len(zero)==6 and len(totals)==96 and len(additional)<=880
    for f,rows in [("prediction.csv",totals),("prediction_primary.csv",primary),
                   ("prediction_zero.csv",zero),("prediction_more.csv",additional),("prediction_seeds.csv",seeds)]:
        table(f,rows)


if __name__=="__main__":
    if sys.argv[1]=="policy":
        policy(sys.argv[2])
    else:
        {"freeze":freeze,"score":score}[sys.argv[1]]()
