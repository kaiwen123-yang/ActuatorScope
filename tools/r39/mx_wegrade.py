"""Freeze causal four-packet predictions before evaluating hidden velocity, load and the 49-way action contrast."""
from mx_wefit import FIT,MODES,SEEDS,key,load,inputs,applied,torch,tensors,setup
from we_bank import GRID,NOISE,DIR,Task,verify,dep,result,export,Path
import numpy as np,os,sys,json,csv
SET=("cal","dev")
OPTIONS=("prior","pair","physics",*MODES)
GF=FIT+("mx_wegrade.py",DIR/"wefit/summary/done.json",*tuple(DIR/"wefit"/key(k,j)/"done.json"for j in SEEDS for k in MODES),
        *tuple(DIR/"wedata"/k/"done.json"for k in SET))
@torch.no_grad()
def forecast(mode,nets,h,a,obs,X):
    if mode in MODES:
        return torch.stack([net(h,a,obs,X)for net in nets]).mean(0)
    e=((obs[:,:,None]-X[:,None])/torch.as_tensor(NOISE.tolist()*4,dtype=X.dtype,device=X.device)).square().sum(-1)
    if mode=="prior":return 0.*e+1./27
    if mode=="pair":
        w=torch.full_like(e,-1.e20)
        w[:,:,[12,14]]=-.5*e[:,:,[12,14]]
        return w.softmax(-1)
    assert mode=="physics"
    return (-.5*e).softmax(-1)
def predict(mode,out):
    setup(62941)
    models=load(mode,"cuda")if mode in MODES else []
    gaps=[]
    for panel in SET:
        data=inputs(panel,False)
        v=tensors([data[k]for k in ("settings","pre","received","signals")])
        pred=forecast(mode,models,*v)
        a,b,c,d=v
        assert pred.shape==(len(a),4,len(GRID))
        single=forecast(mode,models,a,b,c[:,:1].contiguous(),d)
        gap=float(abs(single-pred[:,:1]).max())
        assert gap<2.e-5 and float(abs(pred.sum(-1)-1.).max())<1.e-5 and pred.min()>=0.
        np.savez(out/(panel+".npz"),p=pred.cpu().numpy())
        gaps.append(gap)
    result(dict(mode=mode,gap=max(gaps)))
def scores(x,y,z,cost):
    n=len(x)//8
    mean=lambda a:a.reshape(n,-1).mean(1)
    rms=lambda a:np.sqrt(mean(a*a))
    v=x-z
    row=dict(q4_mrad=rms(v[...,0])*1000.,v4_rad_s=rms(v[...,1]),motor4_mNm=rms(v[...,2])*1000.,
             drag4_mNm=rms(v[...,3])*1000.,q5_mrad=rms(v[...,4])*1000.,v5_rad_s=rms(v[...,5]),
             motor5_mNm=rms(v[...,6])*1000.,drag5_mNm=rms(v[...,7])*1000.)
    u=(y-cost)*np.array([1.,1000.,1000.])
    gap=0.
    for j,k in enumerate(("angle_mrad","rms_mNm","peak_mNm")):
        a=u[...,j];m=a.mean(-1,keepdims=True)
        common=mean(m*m);specific=mean((a-m)**2);total=mean(a*a)
        gap=max(gap,float(abs(common+specific-total).max()))
        row[k]=np.sqrt(total);row[k+"_common"]=np.sqrt(common)
        row[k+"_centered"]=np.sqrt(specific)
        row[k+"_contrast"]=rms(a-a[...,:1])
        row[k+"_fraction"]=common/np.maximum(total,1.e-20)
    # Selection diagnostic with no motor guard. Actual cost labels only appear here.
    j=y[...,0].argmin(-1);truth=cost[...,0];best=truth.min(-1)
    actual=np.take_along_axis(truth,j[...,None],-1)[...,0]
    row["regret_mrad"]=mean(actual-best);row["best"]=mean(j==truth.argmin(-1))
    return row,gap
def grade(panel,out):
    predictions={m:np.load(dep(m)/(panel+".npz"))["p"].astype(float)for m in OPTIONS}
    raw=inputs(panel,True)
    m=raw["hypothesis"].astype(float)
    n=len(m)//8;rows=[];pairs=[];errs=[]
    rng=np.random.default_rng(62943)
    W=rng.multinomial(n,[1./n]*n,size=16000)/n
    samples={}
    for name,q in predictions.items():
        q=q/q.sum(-1,keepdims=True)
        x=q@raw["states"].astype(float)
        y=(q@m.reshape(len(m),27,-1)).reshape(len(m),4,49,3)
        for group,ix in (("all",slice(None)),("endpoints",slice(0,2)),("mixture",slice(2,4))):
            result0,gap=scores(x[:,ix],y[:,ix],raw["target"][:,ix],raw["metrics"][:,ix])
            samples[group,name]=result0;errs.append(gap)
            rows.append(dict(panel=panel,group=group,method=name,n=n,**{k:v.mean()for k,v in result0.items()}))
    for name in OPTIONS:
        if name=="joint":continue
        for region in ("all","endpoints","mixture"):
            a=samples[region,"joint"];b=samples[region,name]
            for k in ("drag4_mNm","drag5_mNm","v5_rad_s","angle_mrad","angle_mrad_centered",
                  "rms_mNm_centered","peak_mNm_centered","regret_mrad"):
                diff=a[k]-b[k];lo,hi=np.quantile(W@diff,[.025,.975])
                pairs.append(dict(panel=panel,group=region,method="joint",reference=name,n=n,metric=k,
                  delta=diff.mean(),low=lo,high=hi,better=int((diff<-1.e-8).sum()),worse=int((diff>1.e-8).sum())))
    assert max(errs)<1.e-6
    export(out/"scores.csv",rows);export(out/"intervals.csv",pairs)
    result(dict(n=n,gap=max(errs)))
def close(out):
    for name in ("scores","intervals"):
        rows=[]
        for k in SET:
            with open(dep("e"+k)/(name+".csv"))as f:rows.extend(list(csv.DictReader(f)))
        export(out/(name+".csv"),rows)
    status=[json.loads((dep("e"+k)/"result.json").read_text())for k in SET]
    result(dict(n=sum(v["n"]for v in status),methods=len(OPTIONS),arms=4,prefixes=8,tails=49,
           closure=max(v["gap"]for v in status),alone=max(json.loads((dep(k)/"result.json").read_text())["gap"]for k in OPTIONS)))
def plan():
    tasks={m:Task("mx_wegrade.py",("predict",m),files=GF,gpu=5300)for m in OPTIONS}
    for k in SET:tasks["e"+k]=Task("mx_wegrade.py",("grade",k),tuple(OPTIONS))
    tasks["summary"]=Task("mx_wegrade.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);op=sys.argv[1]
    if op=="summary":close(out)
    else:dict(predict=predict,grade=grade)[op](sys.argv[2],out)
