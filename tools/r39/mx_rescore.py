"""Feedback-aware scoring. Both gains are nonzero. Check every branch against ITS OWN sensor."""
from collections import defaultdict
from mx_flow import Task
from mx_choice import *
from mx_feedback import GAINS,VARIANTS,ALTS,study_inputs,STEP,N,ROOT,read_runs
from scipy.stats import t as student

def check_command(data,pack,gains):
    offset=np.array(gains)[None,None,:,None,None]
    q=data["initial"][:,:,None,None,:].astype(float)
    u=data["bias"][:,:,None,None,:].astype(float)
    delta=data["slew"][:,:,None,None,None].astype(float)
    biggest=0.
    for j in range(STEPS):
        action=data["base"][:,:,None,None,j,:]+PROFILE[j]*OPTIONS[None,None,None,:,None]*data["direction"][:,:,None,None,:]
        action=action+offset*(data["ref"][:,:,None,None,j,:]-q)
        u=np.clip(action,np.maximum(data["lower"][:,:,None,None,:],u-delta),
                  np.minimum(data["upper"][:,:,None,None,:],u+delta))
        e=np.max(abs(u-pack["cmd"][...,j,:]))
        biggest=max(e,biggest)
        q=pack["y"][...,j,:6].astype(float)
    assert biggest<1.e-6,biggest
    return float(biggest)

# Reduction identical to MX5 except for the two-gain trace consistency check.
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
    # A full command trace may only be compared to its own measured/predicted q.
    errors_u=[check_command(inputs,truth,GAINS)]
    for rep in range(len(cuts)):
        errors_u.append(check_command(inputs,dict(y=reported["y"][rep],cmd=reported["cmd"][rep]),GAINS))
    print(method,max(errors_u),flush=True)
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

def score_study(out):
    x,y=study_inputs(True)
    tables=defaultdict(list);by={}
    for kind,v in it.product(VARIANTS,ALTS):
        name=kind+"_"+v
        folder=dep("m_"+name)
        for key,(rows,pr) in score(x,y,folder,name).items():
            tables[key].extend(rows)
            for label,a in pr.items():by[label+"_"+name]=a
    compares=[]
    for task,l,(name,j) in it.product(TASKS,(0,1),(("prediction",0),("prediction",2),("prediction",4),
                                          ("effects",0),("effects",2),("control",1))):
        if name=="prediction" and j==4 and task=="brake":continue
        prefix=f"{name}_{task}_{l}_"+dict(prediction="4",effects="0",control="track")[name]+"_"
        for variant in VARIANTS:
            for experiment,reference in (("pair","trace"),("trace","original")):
                test=variant+"_"+experiment
                base=variant+"_"+reference
                a=by[prefix+test][:,j]
                b=by[prefix+base][:,j]
                d=a-b
                compares.append(dict(task=task,law=GAINS[l],metric=dict(prediction={0:"q_mrad",2:"tau_Nm",4:"contact_N"},
                    effects={0:"action",2:"interaction"},control={1:"cost"})[name][j],
                    model=test,reference=base,n=len(d),mean=a.mean(),baseline=b.mean(),diff=d.mean(),
                    se=d.std(ddof=1)/np.sqrt(len(d)),lower=int((d<0).sum())))
    for r in compares:
        radius=student.ppf(1-.025/len(compares),r["n"]-1)*r["se"]
        r.update(lo=r["diff"]-radius,hi=r["diff"]+radius)
    export(out/"intervention.csv",compares)
    for k,v in tables.items():export(out/(k+".csv"),v)
    save(out/"by.npz",**by)
    result(dict(n=N,seed=ROOT,trials=N*160,tests=len(compares),gains=GAINS))

def recover():
    root=DIR/"feedback"
    from mx_flow import digest,summary
    assert summary(root)["failed"]==["summary"]
    spec=json.loads((root/"manifest.json").read_text())
    for f,h in spec["inputs"].items():assert digest(Path(f))==h
    out={}
    for key in spec["spec"]["summary"]["deps"]:
        out[key]=str(verify(root/key))
        meta=json.loads((root/key/"done.json").read_text())
        for n in spec["spec"][key]["deps"]:assert meta["deps"][n]==digest(root/n/"done.json")
    assert len(out)==44
    return out

def plan():
    files=[DIR/"feedback/manifest.json",DIR/"feedback/summary/run001/exit.json"]
    files.extend([DIR/"feedback"/k/"done.json" for k in recover()])
    return {"summary":Task("mx_rescore.py",("recover",),files=tuple(files))}

if __name__=="__main__":
    if sys.argv[1]=="recover":os.environ["MX_DEPS"]=json.dumps(recover())
    score_study(Path(os.environ["MX_OUT"]))
