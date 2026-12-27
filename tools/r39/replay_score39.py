"""Audit equivalent command replay and the independent causal modification of a frozen model."""
from base39 import *
from collections import defaultdict
import alias_score39 as score
import replay_path39 as path
from alias_data39 import PHASE,TEST,PILOT
from program_predict38 import profile
from jobs39 import job,run

R=path.B/"report"
PICKS=("temporal","aligned","pair")
EXTRA=("effect_q","effect_shaft","cross_q","cross_shaft","null_cross_q","null_cross_shaft",
        "gain_mrad","changed","large","denied_mrad","loss_mrad","current_rms_A")


def inspect(tag,seed,diag,use):
    n=int(use.sum())
    assert n
    copy={}
    for cut,k in enumerate(PHASE):
        ids=np.repeat(use,2)
        onset=diag["first"][cut,ids].ravel()
        out=dict(group=tag,seed=seed,cut=k,parents=n,examples=2*n,plans=17*2*n,
            split=int((onset>0).sum()),largest_shift_mrad=diag["nominal_mrad"][cut,ids].max(),
            **{"first_"+str(i):int((onset==i).sum())for i in range(21)})
        details=[]
        for name in path.OPTIONS:
            x={a.split(name+"_",1)[1]:y[cut,ids]for a,y in diag.items()if a.startswith(name+"_")}
            # Longest prefix first: aligned_* and aligned_fixed_* are different comparisons.
            details.append(dict(group=tag,seed=seed,cut=k,check=name,examples=2*n,
                switches=int(x["choice"].sum()),same_command_slots=int(x["identical_order"].sum()),
                changed_orders=int((x["command"]>1.e-7).sum()),
                prefix_any=int((x["prefix"]!=0.).sum()),prefix_over=int((x["prefix"]>1.e-7).sum()),
                max_prefix=float(x["prefix"].max()),shaft_max=float(x["shaft"].max()),
                command_max=float(x["command"].max()),load_mrad=1.e3*x["load_rms"].mean(),
                shaft_Nm=x["shaft_rms"].mean(),max_grid=x["peak"].max()))
        copy[k]=(out,details)
    return copy


def quality(member,raw,a):
    truth=a["sequence"][member,...,4:7].astype("d")
    estimate=np.einsum("nkwhc,nw->nkhc",raw["mechanics"].astype("d"),raw["weights"].astype("d"))
    def effect(x):
        acted=x[:,1:]-x[:,:1]
        return acted[::2]-acted[1::2]
    real=effect(truth)
    predicted=effect(estimate)
    sq=lambda x:(x*x).mean((1,2))
    cross=(real*predicted).mean((1,2))
    power=sq(predicted)
    known=sq(real)
    gap=sq(predicted-real)
    diff=float(abs(gap-(known+power-2.*cross)).max())
    assert diff<1.e-10
    return dict(truth=known,estimate=power,inner=cross,mse=gap)


def distribution(seeds,order):
    combined={}
    for key in (*score.CORE,*EXTRA):
        u=np.stack([r[key]for r in seeds])
        combined[key]=u[order,np.arange(len(order))]if key in score.CONTROL else u.mean(0)
    return combined


def summarize():
    assert read(path.LOCK)["source"]==path.source()
    flags=[]
    clock=[]
    curves=[]
    pooled=defaultdict(list)
    lookup={(w["group"],w["cut"],w["model"],w["subset"]):w for w in table(score.R/"alias_cases.csv")}
    checks=[]
    for tag in TEST:
        truth=score.truth(tag)
        latent=score.inputs(tag,True)
        order=score.u.assign(tag)[::2]-6101
        material={}
        positive=latent["load"]>0.
        for s in SEEDS:
            fixed,diagnostic=path.fetch(tag,s)
            material["aligned",s]=fixed
            for m in ("temporal","pair"):
                material[m,s]=path.original.load_locked(m,s,tag)
            for subset,keep in (("positive",positive),("null",~positive)):
                batches=inspect(tag,s,diagnostic,keep)
                for row,details in batches.values():
                    clock.append(dict(subset=subset,**row))
                    flags.extend([dict(subset=subset,**a)for a in details])
        for j,k in enumerate(PHASE):
            whole={}
            for key in PICKS:
                x=[profile(material[key,s],j)for s in SEEDS]
                values=[score.measures(j,v,truth,latent)for v in x]
                merged=distribution(values,order)
                profiles=[quality(j,v,truth)for v in x]
                whole[key]=merged
                for group,mask in (("positive",positive),("null",~positive)):
                    metrics={q:float(u[mask].mean())for q,u in merged.items()}
                    if key!="aligned":
                        prior=lookup[tag,k,key,group]
                        gap=max(abs(float(prior[h])-y)for h,y in metrics.items())
                        checks.append(gap)
                        assert gap<1.e-10
                    vals={q:np.stack([t[q][mask]for t in profiles]).mean((0,1))for q in profiles[0]}
                    scale=vals['estimate'][1]
                    z=vals['inner'][1]
                    factor=np.clip(z/scale,0.,1.) if scale>0. else 0.
                    collapsed=vals['truth'][1]+factor*factor*scale-2.*factor*z
                    curves.append(dict(group=tag,cut=k,model=key,subset=group,parents=int(mask.sum()),
                          **metrics,mean_square_Nm2=vals['mse'][1],true_square_Nm2=vals['truth'][1],
                          estimate_square_Nm2=scale,cross_term_Nm2=z,oracle_shrink=factor,
                          hindsight_mse_Nm2=collapsed))
            for key in PICKS:
                for quantity in (*score.CORE,*EXTRA):
                    pooled[key,k,quantity].append(whole[key][quantity][positive])
        del material
        print(tag,len(flags),max(checks),flush=True)
    averages=[]
    pairs=[]
    for m in PICKS:
        for k in PHASE:
            row=dict(model=m,cut=k,parents=1792)
            for q in (*score.CORE,*EXTRA):
                x=np.stack(pooled[m,k,q])
                assert x.shape==(4,448)
                row[q]=x.mean()
                if m!="aligned" and q in score.CORE:
                    a=np.stack(pooled["aligned",k,q])
                    pairs.append(dict(first="aligned",other_model=m,cut=k,metric=q,**score.comp(a,x,42)))
            averages.append(row)
    assert len(pairs)==42
    diagnostics=[]
    for subset in ("positive","null"):
        for cut in PHASE:
            for test in path.OPTIONS:
                match=[v for v in flags if (v["subset"],v["cut"],v["check"])==(subset,cut,test)]
                assert len(match)==12
                count=sum(v["examples"]for v in match)
                y=dict(subset=subset,cut=cut,check=test,examples=count)
                for h in ("switches","same_command_slots","changed_orders","prefix_any","prefix_over"):
                    y[h]=sum(v[h]for v in match)
                for h in ("max_prefix","shaft_max","command_max","max_grid"):
                    y[h]=max(v[h]for v in match)
                for h in ("load_mrad","shaft_Nm"):
                    y[h]=np.mean([v[h]for v in match])
                diagnostics.append(y)
    meta={}
    for name,rows in (("details",flags),("splits",clock),("scores",curves),("means",averages),("pairs",pairs),
                     ("diagnosis",diagnostics)):
        f=R/("replay_"+name+".csv")
        export(f,rows)
        meta[name]=dict(count=len(rows),sha=sha(f))
    write(R/"replay_check.json",dict(tables=meta,source={**path.source(),**signed(__file__,score.__file__)},
             originals=len(checks),max_gap=max(checks),signature=sha(path.LOCK)))
    print("complete",len(checks),max(checks),flush=True)


def pilot():
    _,diag=path.fetch(PILOT,6101)
    result=inspect(PILOT,6101,diag,np.ones(64,bool))
    output=[]
    for h,z in result.values():
        for point in z:
            output.append(dict(**point,divergent=h["split"],plans=h["plans"]))
    export(R/"replay_pilot.csv",output)
    print(len(output),sum(h["switches"]for h in output if h["check"]=="aligned"),flush=True)


if __name__=="__main__":
    if "pilot"in sys.argv:
        pilot()
    elif "score"in sys.argv:
        summarize()
    else:
        tables=[R/("replay_"+k+".csv")for k in ("details","splits","scores","means","pairs","diagnosis")]
        item=job("scores",["replay_score39.py","score"],[*tables,R/"replay_check.json"],
              inputs=[path.LOCK,OUT/"state/replaypaths.report.json",score.R/"alias_scored.json"],
              sources=[SRC/"replay_path39.py",SRC/"alias_score39.py"])
        run("replayscore",[item],dict(cpu=1,gpu=1),check="--check"in sys.argv)
