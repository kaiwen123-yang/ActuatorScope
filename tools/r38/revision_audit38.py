"""Fixed-weight interventions: distinguish authority, regularization and physical readout.
Only the designated development validation fold may be accessed."""
import sys
from pathlib import Path
import numpy as np
import torch as t

from core38 import D, read, write, load, save, checked, sha, signed, SEEDS, physical, raw
import model38 as m
import bank37 as bank
import plant38 as sim
import closed38
from base37 import SCALE

OUT = D/"revision"
OUT.mkdir(exist_ok=True)
TAGS = ("joint","direct","fixedmass","retain","no_write","last4","inertia","torque",
        "friction","drive","preview_torque")
SPLITS = ("all","external_present","external_absent",*sim.LABELS[:-1])


def local(net,state,actual,y):
    _,s,h,e,prior,_,_,z = state
    x = net.basis(t.cat([s,h,e,y,z],-1)).float()
    v = x[...,:12].unflatten(-1,(3,4)).tanh()
    r = (12.*(actual[:,None]-y[...,:3])).asinh()
    solved = m.project(v,r)
    transpose = (v*r[...,None]).sum(-2)
    weight = prior.softmax(-1)
    def pool(q):
        return (weight*q).sum(1)
    raw = t.stack([pool(solved.norm(dim=-1)),pool(transpose.norm(dim=-1)),
                   pool((solved-transpose).norm(dim=-1)),pool(v.square().sum((-2,-1)).sqrt()),
                   pool(r.norm(dim=-1))],-1)
    return raw


@t.inference_mode()
def predict(net,b,tag):
    # All changes are interventions on the same frozen joint model and its causal state.
    net.method = tag if tag in ("direct","fixedmass","retain")else "joint"
    c,x,rx,info,taps,f = [b[k]for k in m.old.FIELDS]
    state = net.initial(c)
    u,ref = m.base.standardize(x)
    measurements = []
    for j in range(x.shape[1]):
        prior,y = net.advance_worlds(state,u[:,j],ref[:,j])
        if tag=="joint":
            measurements.append(local(net,prior,rx[:,j],y))
        state = net.receive(prior,rx[:,j],y)
        z = state[7]
        if tag=="no_write":
            z = t.zeros_like(z)
        if tag=="last4" and j>=x.shape[1]-4:
            z = prior[7]
        if tag in ("inertia","torque","friction","drive"):
            which = ("inertia","torque","friction","drive").index(tag)
            z = z.clone()
            z[...,which] = 0.
        state = (*state[:7],z)
        if j%8==7:
            state = net.update(state,info[:,j//8],taps[:,j//8])
    external = net.external(state)
    if tag=="preview_torque":
        change = state[7].clone()
        change[...,1] = 0.
        state = (*state[:7],change)
    wave = net.roll_open(state,f)
    if tag=="joint":
        original = net(*[b[k]for k in m.old.FIELDS])
        t.testing.assert_close(original[1],wave,atol=1e-7,rtol=0.)
    result = dict(wave=wave.cpu().numpy()*SCALE,external=external.cpu().numpy())
    if measurements:
        result["updates"] = t.stack(measurements,1).cpu().numpy()
    return result


def one(seed):
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(.068)
    t.backends.cuda.matmul.allow_tf32 = False
    net = m.fetch("joint",seed)
    b = checked("valid","physics",m.old.FIELDS)
    files = {}
    for condition in TAGS:
        parts = []
        for i in range(0,len(b["rx"]),512):
            a = {k:bank.tensor(v[i:i+512])for k,v in b.items()}
            parts.append(predict(net,a,condition))
        p = OUT/f"{condition}_{seed}.npz"
        save(p,**{k:np.concatenate([s[k] for s in parts]) for k in parts[0]})
        files[condition] = sha(p)
        print(seed,condition,flush=True)
    write(OUT/f"lock_{seed}.json",dict(source=signed(__file__,m.__file__),
        bank=sha(physical("valid")),weight=sha(D/"models"/f"joint_{seed}.pt"),files=files))


def report():
    rows,comparisons = [],[]
    for seed in SEEDS:
        q = read(OUT/f"lock_{seed}.json")
        assert q["source"]==signed(__file__,m.__file__) and q["bank"]==sha(physical("valid"))
        for key,digest in q["files"].items():
            assert sha(OUT/f"{key}_{seed}.npz")==digest
    h = checked("valid","teacher",("truth","label","z"))
    z = h["z"]
    gold = h["truth"].astype("d")
    external = np.where(z[:,16]<160,z[:,23],0.)
    labels = np.array(sim.LABELS)[h["label"]]
    def groups():
        yield "all", np.ones(len(labels),bool)
        yield "external_present", external[1::2]!=0
        yield "external_absent", external[1::2]==0
        for k in sim.LABELS[:-1]:
            yield k,labels==k
    rms = lambda a: np.sqrt(np.mean(a*a,axis=(1,2)))
    pair = closed38.pair
    cases = {}
    for tag in TAGS:
        allseeds = []
        for seed in SEEDS:
            v = load(OUT/f"{tag}_{seed}.npz")
            base = load(OUT/f"joint_{seed}.npz")
            error = v["wave"]-gold
            change = v["wave"].astype("d")-base["wave"]
            tau = abs(v["external"]-external)
            metrics = dict(q_mrad=pair(rms(error[...,3])*1000.),shaft_Nm=pair(rms(error[...,4])),
                amps=pair(rms(error[...,5])),external_change_arm_Nm=tau[1::2],
                external_first_arm_Nm=tau[::2],external_zero_Nm=abs(external[1::2]),
                modified_q_mrad=pair(rms(change[...,3])*1000.),modified_shaft_Nm=pair(rms(change[...,4])))
            true_diff = gold[:,1:,:,3]-gold[:,:1,:,3]
            pred_diff = v["wave"][:,1:,:,3].astype("d")-v["wave"][:,:1,:,3]
            res = pred_diff-true_diff
            metrics.update(interaction_mrad=1000.*rms(res[1::2]-res[::2]))
            allseeds.append(metrics)
            if tag=="joint":
                a = v["updates"].astype("d")
                assert a.shape==(2048,112,5)
                for split,mask in groups():
                    y = a[1::2][mask].mean((0,1))
                    rows.append(dict(seed=seed,group=split,parents=int(mask.sum()),
                                 projected=y[0],transpose=y[1],difference=y[2],basis_frobenius=y[3],
                                 innovation=y[4],relative_difference=y[2]/max(1e-10,y[1])))
        cases[tag] = {k:np.stack([e[k] for e in allseeds])for k in allseeds[0]}
    for tag,mtr in cases.items():
        for split,mask in groups():
            row = dict(ablation=tag,group=split,parents=int(mask.sum()))
            for key,d in mtr.items():
                row[key] = d[:,mask].mean()
                contrast = (d-cases["joint"][key])[:,mask].mean(0)
                row[key+"_difference"] = contrast.mean()
                row[key+"_worse"] = int((contrast>1e-9).sum())
            comparisons.append(row)
    closed38.export(OUT/"revision_operator.csv",rows)
    closed38.export(OUT/"revision_intervention.csv",comparisons)
    print(len(rows),len(comparisons),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        assert int(sys.argv[1]) in SEEDS
        one(int(sys.argv[1]))
