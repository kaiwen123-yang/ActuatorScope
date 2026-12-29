"""Check chronology, matched roots, loss of action space and uncertainty by whole parent."""
from mx_flow import DIR,verify,verify_graph,write
from mx_fork import ALL,OPTIONS,save,export,execute,TASKS
from pathlib import Path
from scipy.stats import t as student
import sys,numpy as np,json,csv

def audit(graph,out,check_episodes=True):
    verify_graph(graph,True)
    root=DIR/graph
    central=verify(root/"summary")
    out.mkdir(exist_ok=False)
    results=json.loads((central/"result.json").read_text())
    manifest=json.loads((root/"manifest.json").read_text())["spec"]
    truth=[k for k in manifest if k[0]=='t' and k[1:].isdigit()]
    models=[k for k in manifest if k.startswith("m_")]
    receipt=lambda k:json.loads((root/k/"done.json").read_text())
    latest=max(receipt(k)["ended"] for k in models)
    first=min(receipt(k)["started"] for k in truth)
    assert latest<=first
    verify_fields=[]
    from collections import defaultdict
    gap=defaultdict(list)
    for key in truth:
        v=verify(root/key)
        expected=receipt(key)["deps"]
        assert all(k in expected for k in models)
        with np.load(v/"actual.npz")as d:
            allstats=d["all"]
            if check_episodes and int(key[1:]) in (0,64):
                seed,i,j=map(int,manifest[key]["args"][1:])
                spot=execute(seed,i,verify(root/f"p{i}"),i)
                for field in spot:np.testing.assert_array_equal(spot[field],d[field][0])
                verify_fields.append(i)
        for ix,(task,phase,side) in enumerate(ALL):
            s=allstats[:,ix,1]
            f=task in ("pad","pull")
            primary=s[:,:,int(f)]
            b=s[:,:,6:]
            add=b>b[:,0:1,:]+1.e-7
            rise=(s[:,:,3]>s[:,0:1,3]+1.e-7) if f else np.zeros_like(primary,bool)
            gain=primary[:,0:1]-primary
            eligible=(gain>1.e-7)&~add.any(2)&~rise
            possible=(gain>1.e-7)
            # Allow the oracle to pick the best branch only after all outcomes exist.
            gap[task,phase].append(np.stack([possible.any(1),eligible.any(1),possible.sum(1),
                eligible.sum(1),add[:,1:].sum((1,2))/4.,gain.max(1),
                np.where(eligible,gain,0.).max(1),((gain>1.e-7)&~add.any(2)).any(1)],1))
    counts=[]
    for (task,phase),vals in gap.items():
        v=np.concatenate(vals)
        counts.append(dict(task=task,phase=phase,n_legs=len(v),can_gain=int(v[:,0].sum()),
            strict_gain=int(v[:,1].sum()),candidates=int(v[:,2].sum()),admissible=int(v[:,3].sum()),
            bad_dimensions=v[:,4].mean(),upper=v[:,5].mean(),strict_upper=v[:,6].mean(),
            guard_except_pressure=int(v[:,7].sum())))
    export(out/"mx_opportunity.csv",counts)
    a=np.load(central/"parents.npz")
    stats=[]
    for task in TASKS:
        for l in (0,1):
            for group,fields,ind in (("prediction",("q_mrad","i_A","tau_Nm","net_N","contact_N","u_mrad"),"4"),
                                     ("effects",("action_error","zero_act","gamma_error"),"0"),
                                     ("control",("base","cost","gain"),"track")):
                for j,k in enumerate(fields):
                    if k in ("base","zero_act","gain") or (task=="brake" and k=="contact_N"):continue
                    pre=f"{group}_{task}_{l}_{ind}_"
                    for base in ("gru","transformer","residual"):
                        diff=a[pre+"hybrid"][:,j]-a[pre+base][:,j]
                        stats.append(dict(task=task,feedback=l,metric=k,base=base,n=len(diff),difference=diff.mean(),
                                          se=diff.std(ddof=1)/np.sqrt(len(diff)),lower=int((diff<0).sum())))
    for r in stats:
        lim=r["se"]*student.ppf(1-.025/len(stats),r["n"]-1)
        r.update(lo=r["difference"]-lim,hi=r["difference"]+lim)
    export(out/"mx_crossdiff.csv",stats)
    for name in ("effects","control","prediction","phase"):
        (out/("mx_fork_"+name+".csv")).write_bytes((central/(name+".csv")).read_bytes())
    write(out/"mx_cross.json",dict(**results,lock=latest,first_truth=first,
            replay_parents=verify_fields,paired_columns=len(stats)))
    print(results,latest,first,verify_fields)

if __name__=="__main__":audit("cross",Path(sys.argv[1]))
