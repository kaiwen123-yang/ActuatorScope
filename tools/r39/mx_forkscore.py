"""Check sealed choices against their own high-resolution simulated responses."""
import json
from mx_fork import *
from mx_choice import legal_arrays,reduce_score,METHODS,MODELS

def read_runs(folders):
    a={"y":[],"cmd":[],"error":[],"all":[]}
    for path in folders:
        with np.load(path/"actual.npz")as f:
            for k in a:a[k].append(f[k])
    return {k:np.concatenate(v) for k,v in a.items()}

def score(inputs,truth,folder,method):
    raw=truth["all"]
    mode=inputs["task"][:,:,None,None]
    force=(mode==0)|(mode==3)
    loss=np.where(force,raw[...,1],raw[...,0])
    # Evaluate every millisecond of execution, including the trace maxima over integration stages.
    inc=(raw[...,6:]>raw[...,:1,6:]+1.e-7).any(-1)
    grew=(raw[...,6:]>1.05*raw[...,:1,6:]+1.e-7).any(-1)
    pk=raw[...,3]
    forbid=np.where(force,pk>pk[...,:1]+1.e-7,False)
    ok=~(inc|forbid)
    optimum=loss.min(-1)
    best=np.where(ok,loss,np.inf).min(-1)
    oracle=loss[...,0]-best
    endpoint=reduce_score(truth["y"],truth["error"],inputs)[0]
    with np.load(folder/"forecast.npz")as p:
        reported={k:p[k] for k in p.files}
    cuts=reported["choice"]
    assert np.max(abs(truth["cmd"][:,:,:,:,0]-reported["cmd"][:,:,:,:,:,0]))<1.e-6
    assert np.max(abs(truth["cmd"][:,:,0]-reported["cmd"][:,:,:,0]))<1.e-6
    n=len(raw);mu=[];ct=[];ef=[];phase=[]
    get=lambda ar,s:np.take_along_axis(ar,s[...,None],axis=-1)[...,0]
    for seed in range(len(cuts)):
        pred=reported["y"][seed]
        modelcost=reported["score"][seed]
        errors=pred-truth["y"][...,:pred.shape[-1]]
        actcost=modelcost-modelcost[...,:1]
        actualcost=endpoint-endpoint[...,:1]
        # Mechanism effects vs zero. Four candidate contrasts to the zero correction.
        for ti,t in enumerate(TASKS):
            ix=slice(ti*4,ti*4+4)
            for l in (0,1):
                def D(x):return x[:,ix,l]
                q=D(errors)
                for h in [1,4]:
                    dh=q[:,:,:,h-1,:]
                    values=[rms(dh[:,:,:,:6],(1,2,3))*1000,rms(dh[:,:,:,6:12],(1,2,3)),
                        rms(dh[:,:,:,12:18],(1,2,3)),rms(dh[:,:,:,24],(1,2)),rms(dh[:,:,:,25],(1,2)),
                        rms(D(reported["cmd"][seed]-truth["cmd"])[:,:,:,h-1],(1,2,3))*1000]
                    mu.append((t,l,h,seed,np.stack(values,1)))
                def effects(x):
                    # [N,early/late,mechanism,action] -> intervention difference.
                    x=D(x)[:,:,1:].reshape(n,2,2,4)
                    return x[:,:,1]-x[:,:,0]
                a,b=effects(actualcost),effects(actcost)
                diff=D(actcost-actualcost)[:,:,1:]
                fields=[rms(diff,(1,2)),rms(D(actualcost)[:,:,1:],(1,2)),rms(b-a,(1,2)),
                        rms(a,(1,2)),rms((b-a)[:,0],1),rms(a[:,0],1),rms((b-a)[:,1],1),rms(a[:,1],1),
                        ((D(actualcost)[:,:,1:]*D(actcost)[:,:,1:])<0).mean((1,2))]
                ef.append((t,l,0,seed,np.stack(fields,1)))
                for j,name in enumerate(METHODS):
                    index=cuts[seed,...,j]
                    got=get(loss,index)
                    bad=get(inc,index)
                    bad5=get(grew,index)
                    valid=get(ok,index)
                    pkdiff=get(pk,index)-pk[...,0]
                    rival=get(raw[...,4],index)-raw[...,0,4]
                    dscore=loss[...,0]-got
                    x=[loss[...,0],got,dscore,dscore*valid,got-optimum,loss[...,0]-optimum,oracle,
                       index!=0,bad,bad5,~valid,(dscore>1.e-7)&valid,dscore< -1.e-7,
                       pkdiff,rival,get(reported["ok"][seed],index)&~valid]
                    ct.append((t,l,name,seed,np.stack([D(v).mean(1) for v in x],1)))
                    for ph in (0,1):
                        phase.append((t,l,name+str(ph),seed,np.stack([D(v)[:,2*ph:2*ph+2].mean(1)for v in x],1)))
    metrics=("q_mrad","i_A","tau_Nm","net_N","contact_N","u_mrad")
    intervention=("action_rmse","zero_action","gamma_rmse","zero_gamma","early_gamma","early_zero",
                  "late_gamma","late_zero","opposed")
    control=("base","selected","improve","qualified_gain","regret","possible","strict_possible",
             "change","extra","plus5","ineligible","qualified_win","worse","peak_delta_N","speed_delta","false_admit")
    def merged(bag,names,tag):
        group={}
        for t,l,v,seed,x in bag:
            group.setdefault((t,l,v),[]).append(x)
        rows=[];results={}
        for (t,l,v),xs in group.items():
            y=np.mean(xs,axis=0)
            assert len(xs)==len(cuts) and np.isfinite(y).all()
            results[f"{tag}_{t}_{l}_{v}"]=y
            vals=dict(zip(names,y.mean(0)))
            if t=="brake" or (t=="lift" and method=="linear"):
                if tag=="prediction":vals["contact_N"]=""
            rows.append(dict(task=t,law=l,metric=v,model=method,n=n,seeds=len(cuts),**vals))
        return rows,results
    return {tag:merged(bag,names,tag)for tag,bag,names in (
          ("prediction",mu,metrics),("effects",ef,intervention),("control",ct,control),("phase",phase,control))}

def summary(out):
    # Explicit numeric sorting avoids treating the prefix character as a digit.
    keys=json.loads(os.environ["MX_DEPS"])
    ids=sorted(int(k[1:])for k in keys if k.startswith("p") and k[1:].isdigit())
    x=legal_arrays([dep(f"p{i}") for i in ids])
    y=read_runs([dep(f"t{i}") for i in ids])
    rows={};data={}
    for method in MODELS:
        packs=score(x,y,dep("m_"+method),method)
        for tag,(rr,values) in packs.items():
            rows.setdefault(tag,[]).extend(rr)
            for k,v in values.items():data[k+"_"+method]=v
    for k,rr in rows.items():export(out/(k+".csv"),rr)
    save(out/"parents.npz",**data)
    result(dict(roots=len(x["task"]),episodes=len(x["task"])*len(ALL),forecasters=len(MODELS),
                trials=int(np.prod(y["all"].shape[:4])),fields={k:len(b)for k,b in rows.items()}))

if __name__=="__main__":summary(Path(os.environ["MX_OUT"]))
