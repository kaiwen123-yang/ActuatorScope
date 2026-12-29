"""P2 scoring for whole feedback-law changes. Only the scorer sees the executed outcomes."""
import json
from scipy.stats import t as student
from dx_lawnet import *

SCORE_FILES=LAWFILES+("dx_lawscore.py","mx_dxlawtrain.py",DIR/"dxlawtrain/summary/done.json")
COSTS=("F_prediction_N","xy_prediction_mm","pressure_peak_N","current_peak_A","shaft_peak_Nm",
       "F_effect_N","xy_effect_mm","current_effect_A","shaft_effect_Nm","coupling_N",
       "decision_cost","regret","force_after_N","xy_after_mm","selected_pressure_N","altered",
       "worse_cost","any_load_up","load_up5","strict","oracle_gap")
def gather_records(split,inputs=True,labels=True):
    x=[];y=[]
    for g in ffblocks(split):
        name=verify(DIR/"dxforkforce"/g,False)
        if inputs:
            with np.load(name/"input.npz")as a:x.append(dict(a))
        if labels:y.append(np.load(name/"post.npz")["y"])
    return ({k:np.concatenate([t[k]for t in x])for k in x[0]}if x else None),(np.concatenate(y)if y else None)

def legal_ridge(x):
    # 136 causal channels, the previous time point, known references and the predicted outcome of
    # the zero action plus the action range. Fit every candidate separately with a common design.
    t=np.asarray(FORK_TICKS)
    baseline=x["physical"]
    tare=np.repeat(x["tare"][:,:,None,:],len(t),axis=2)
    xi=np.concatenate([np.ones_like(tare[:,:,:,:1]),tare,x["x"][:,:,t],x["x"][:,:,t-1],x["ctx"],
          baseline[:,:,:,0],baseline[:,:,:,1]-baseline[:,:,:,2],baseline[:,:,:,5]-baseline[:,:,:,0]],axis=3)
    assert np.isfinite(xi).all()
    return xi

def ridge_fit():
    n=0;H=b=0.
    for k in ffblocks("train"):
        folder=verify(DIR/"dxforkforce"/k,False)
        with np.load(folder/"input.npz")as a:x={k:y.astype(float)for k,y in a.items()}
        y=np.load(folder/"post.npz")["y"].astype(float)-x["physical"]
        z=legal_ridge(x);v=z.reshape(-1,z.shape[-1])
        H+=v.T@v;b+=v.T@y.reshape(len(v),-1);n+=len(v)
    return np.linalg.solve(H+n*1.e-5*np.eye(len(H)),b)

def loss(y,target):
    # Prespecified development utility; the original strict control counters are always separate.
    F=np.maximum(y[...,0],0.)
    xy=np.maximum(y[...,1],0.)
    cap=np.maximum(target[...,None],.15)
    return F+.045*xy+.2*np.maximum(0.,y[...,2]-cap-.12)

def choose(y,target):
    return loss(y,target).argmin(-1)

def consequences(pred,truth,target):
    assert pred.shape==truth.shape
    C=loss(truth,target)
    j=choose(pred,target)
    a=np.take_along_axis(truth,j[...,None,None],axis=-2)[...,0,:]
    b=truth[:,:,:,0]
    c=np.take_along_axis(C,j[...,None],axis=-1)[...,0]
    d=a-b
    load=(d[...,5:]>1.e-7).any(-1)
    over5=(a[...,5:]>b[...,5:]*1.05+1.e-7).any(-1)
    strict=(d[...,0]<-1.e-7)&(d[...,1:5]<=1.e-7).all(-1)&~load
    return np.stack([v.mean(2)for v in (c,c-C.min(3),a[...,0],a[...,1],a[...,2],j!=0,
           c>C[...,0]+1.e-7,load,over5,strict,C[...,0]-C.min(3))],2)

def aligned_score(pred,y,target):
    p=pred.astype(float);t=y.astype(float);err=p-t
    delta=err[:,:,:,1:]-err[:,:,:,:1]
    terms=delta-delta[:,:1]
    def score(x,s):return np.sqrt(np.mean((x[...,s]**2).reshape(*x.shape[:2],-1),2))
    metrics=[score(err,k)for k in (0,1,2,slice(17,23),slice(23,29))]
    metrics.extend(score(delta,k)for k in (0,1,slice(17,23),slice(23,29)))
    metrics.append(score(terms,0))
    result0=np.concatenate((np.stack(metrics,2),consequences(p,t,target)),axis=2)
    assert result0.shape[2]==len(COSTS)
    return result0

@torch.inference_mode()
def predict_law(model,x):
    # Re-evaluate the same one-fork input with a growing prefix. No future actual state.
    d={k:torch.from_numpy(a).flatten(0,1)for k,a in x.items()}
    rows=[]
    for j in range(0,len(d["x"]),64):rows.append(model(**{k:a[j:j+64]for k,a in d.items()}))
    pred=torch.cat(rows)
    error=0.
    source=d["x"][:10];tare=d["tare"][:10]
    for slot,t in enumerate(FORK_TICKS):
        h,_=model.encode(source[:,:t+1],tare)
        value=model.query(h[:,-1:],source[:,t:t+1],tare,d["ctx"][:10,slot:slot+1],d["physical"][:10,slot:slot+1])
        error=max(error,float(abs(value[:,0]-pred[:10,slot]).max()))
    assert error<3.e-5
    return pred.numpy().reshape(x["physical"].shape),error

def summaries(x):
    n=len(x);idx=np.arange(n)
    for k,f in enumerate(("seen","drive","surface","both")):
        rows=x[(idx%4>=2)==bool(k%2)]
        v=rows[:,2].copy() if k>=2 else rows[:,:2].mean(1)
        if k<2:v[:,9]=rows[:,1,9]
        yield f,v
    for j,name in enumerate(C_DRIVER):
        p=x[idx%4==j];v=p.mean(1);v[:,9]=p[:,1:,9].mean(1)
        yield name,v
    a=x.mean(1);a[:,9]=x[:,1:,9].mean(1)
    yield "all",a

def tabulate_law(methods,out):
    primary=(("rollout_joint","physical"),("rollout_joint","sensed_joint"),("rollout_joint","raw_joint"),
             ("rollout_joint","rollout"),("rollout_joint","ridge"),("rollout","rollout_input"),
             ("sensed_joint","raw_joint"),("raw_joint","raw"),("rollout_joint","unchanged"))
    rows=[]
    for k,v in methods.items():
        for group,x in summaries(v):
            row={key:q for key,q in zip(COSTS,x.mean(0))}
            if k in ("unchanged","oracle"):
                for name in COSTS[:10]:row[name]=""
            rows.append(dict(model=k,group=group,n=len(x),**row))
    pairs=[]
    for a,b in primary:
        for group,v in summaries(methods[a]-methods[b]):
            if group not in ("seen","drive","surface","both","all"):continue
            for k in (0,1,5,6,7,9,10,12,13,17,18,19):
                if k<10 and b=="unchanged":continue
                pairs.append((dict(method=a,ref=b,group=group,metric=COSTS[k]),v[:,k]))
    contrasts=[]
    for row,v in pairs:
        q=student.ppf(1.-.025/len(pairs),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        contrasts.append(dict(**row,n=len(v),delta=v.mean(),lo=v.mean()-q,hi=v.mean()+q,lower=int(sum(v<0))))
    export(out/"law.csv",rows)
    export(out/"compare.csv",contrasts)
    return len(contrasts)
