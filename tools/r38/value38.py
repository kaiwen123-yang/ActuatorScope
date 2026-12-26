"""Build the observable probe prefixes separately from the privileged action labels."""
import sys
from pathlib import Path
import hashlib
import csv
import numpy as np
from scipy.stats import t
from core38 import D, SEEDS, sha, read, write, signed, save, load
import information38 as oracle
import closed38

OUT = D/"value"
OUT.mkdir(exist_ok=True)
GROUPS = oracle.KINDS
CUTS = oracle.CUTS
VERSIONS = dict(joint=SEEDS,plain=SEEDS,full=SEEDS,gru=SEEDS,hot=(0,))


def input_file(group):
    return OUT/(group+"_seen.npz")


def prepare(group):
    pilot = group=="pilot"
    seed = 3801600 if pilot else 3801601+GROUPS.index(group)
    src = oracle.ROOT/(("mix" if pilot else group)+"_"+str(seed)+".npz")
    if not pilot:
        assert read(oracle.ROOT/f"result_{group}.json")["inputs"]==sha(src)
    a = load(src)
    # Sensor responses to the fixed prefixes are permitted only up to the decision cutoff.
    # They contain no indication of world membership or of a scheduled future event.
    obs,cost,load_grid = [],[],[]
    for j in (1,2):
        signal,prices,burden = oracle.execute(a,j)
        obs.append(oracle.sim.ref.receive(signal,a["noise"][:,None]))
        cost.append(prices["all"])
        load_grid.append(burden)
    visible = input_file(group)
    teacher = OUT/(group+"_label.npz")
    save(visible,commands=a["commands"],packet=a["packet"],schedule=a["schedule"][:,1:],
         plans=a["plans"],ref=a["ref"],new=np.stack(obs,1))
    save(teacher,loss=np.stack(cost,1),burden=np.stack(load_grid,1))
    write(OUT/(group+".json"),dict(visible=sha(visible),target=sha(teacher),raw=sha(src),parents=len(a["z"])//2))


def tags():
    return [(v,s)for v in VERSIONS for s in VERSIONS[v]]


def check():
    per = {}
    for m,s in tags():
        file = OUT/f"{m}_{s}.json"
        stamps = read(file)
        for g in GROUPS:
            assert sha(OUT/f"{g}_{m}_{s}.npz")==stamps["files"][g]
            assert stamps["inputs"][g]==sha(input_file(g))
        per[file.stem]=sha(file)
    write(OUT/"lock.json",per)


def table():
    check()
    summary,paired = [],[]
    for group in GROUPS:
        m = read(OUT/(group+".json"))
        label = OUT/(group+"_label.npz")
        assert sha(label)==m["target"]
        true = load(label)
        ix = np.arange(m["parents"])[:,None]
        arm = np.array([0,1])[None]
        for name,seeds in VERSIONS.items():
            decisions = [load(OUT/f"{group}_{name}_{s}.npz")for s in seeds]
            for gate in ("tracking","filtered"):
                losses = {}
                for j,n in enumerate(CUTS):
                    for policy in ("natural","probe","screen"):
                        field = []
                        for data in decisions:
                            trial = data["screen"][:,j].astype(int)
                            choice = data[gate][:,:,:,j].astype(int)
                            assert np.all(choice[:,:,0]==choice[:,:,1]) if j==0 else True
                            active = trial if policy=="screen" else np.full_like(trial,int(policy=="probe"))
                            p = active[:,None]
                            pick = choice[ix,p,arm]
                            cost = true["loss"][ix,p,arm,pick]
                            burden = true["burden"][ix,p,arm,pick]
                            native = true["burden"][ix,p,arm,0]
                            natural = true["burden"][ix,np.zeros_like(p),arm,choice[:,0]]
                            switched = (pick!=0)
                            risk = ((burden-native)>1e-7).any(2)
                            field.append(dict(loss=cost.mean(1),active=active,edit=switched.mean(1),
                                harm=risk.mean(1),against_natural=((burden-natural)>1e-7).any(2).mean(1),
                                cap=data["upper"][ix,p,j].reshape(-1),possible=data["opportunity"][ix,p].reshape(-1),
                                regret=(cost-true["loss"][ix,p,arm].min(-1)).mean(1)))
                        a = {k:np.stack([e[k]for e in field]) for k in field[0]}
                        losses[policy,n] = a["loss"]
                        den = len(seeds)*m["parents"]*2
                        switches = int(round(a["edit"].mean()*den))
                        bad = int(round(a["harm"].mean()*den))
                        summary.append(dict(group=group,method=name,gate=gate,prefix=policy,available=n,
                            parents=m["parents"],seeds=len(seeds),histories=den,pulsed_parents=int(a["active"].sum()),
                            upper_mrad=a["cap"].mean(),perfect_mrad=a["possible"].mean(),loss_mrad=a["loss"].mean(),
                            conditional_regret_mrad=a["regret"].mean(),changed=switches,added=bad,
                            conditional_increase=bad/switches if switches else "",
                            above_natural=a["against_natural"].mean()))
                if gate=="tracking":
                    row = lambda prefix,k:losses[prefix,0]-losses[prefix,k]
                    comparisons = dict(natural4=row("natural",4),natural8=row("natural",8),
                            screened=losses["natural",8]-losses["screen",8],
                            interaction=row("probe",8)-row("natural",8))
                    for key,series in comparisons.items():
                        diff = series.mean(0)
                        size = len(diff)
                        width = t.ppf(1-.025/28,size-1)*diff.std(ddof=1)/np.sqrt(size)
                        paired.append(dict(group=group,model=name,contrast=key,parents=size,
                            primary=int(name=="joint"),gain_mrad=diff.mean(),low=diff.mean()-width,
                            high=diff.mean()+width,benefited=int((diff>1.e-7).sum()),lost=int((diff< -1.e-7).sum()),
                            seed1=series[0].mean(),seed2=series[1].mean() if len(series)>1 else "",
                            seed3=series[2].mean() if len(series)>2 else ""))
    assert sum(row["primary"]for row in paired)==28 and len(summary)==1260
    closed38.export(OUT/"active.csv",summary)
    closed38.export(OUT/"active_paired.csv",paired)
    print("reconciled",len(summary),len(paired),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        for k in ("pilot",*GROUPS):
            prepare(k)
            print("data",k,flush=True)
    else:
        table()
