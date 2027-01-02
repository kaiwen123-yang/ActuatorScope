"""Evaluate the signed derivative, the learned time series and the derived cost separately."""
from pathlib import Path
import numpy as np
import torch
from td_data import dataset,construct,KEYS,READ
from td_twin import tensor,order,rhs,physical,target
from td_unit import causal
from mx_tdfit import (VARIANTS,CONFIG,TOP,DIR,Task,result,verify,dep,models,paths,chunk,FIT,CAL,export,setup,
                       os,sys,json)
from mx_tcplan import DEV,read,asset,tag
from mx_tcexec import KIND,old,plans
from mx_flow import digest
from scipy.stats import rankdata
EXTENDED=("kernel","prior","gradient","integral",*VARIANTS)
SOURCE=CONFIG+("mx_tdcheck.py","td_unit.py","mx_tdfit.py","mx_tcplan.py","mx_tcexec.py","mx_tcfactor.py",
    "tc_core.py",DIR/"tdfit/summary/done.json",DIR/"tcfactor/summary/done.json",DIR/"tcgrade/summary/done.json",
    *(p/"done.json"for k in VARIANTS for p in paths(k)))
def score_pred(d,u,k,bank=None,checks=False):
    v=rhs(d["kernel"],u)
    if k not in VARIANTS:
        level=d["base"]if k in ("kernel","prior")else d["learn"]
        base,power=physical(level,v,d["prefix"],d["past"])
        slope=rhs(d["gradient"],u)if k=="gradient"else rhs(d["physical"],u)
        q=power if k in ("kernel","integral")else slope
        return dict(effect=v,current=d["hist"][...,53:66],level=level,fee=q,sigma=torch.zeros_like(q),
                    probability=torch.stack(((q>1.e-7).float(),(q>.05*base+1.e-7).float()),-1),power=power),0.
    out=[];gap=0.
    for net in bank:
        if checks:gap=max(gap,causal(net,d,u[:,:4])["gap"])
        out.append(net(*target(d),u))
    a={n:torch.stack([p[n]for p in out])for n in out[0]}
    b={k:v.mean(0)for k,v in a.items()}
    b["sigma"]=torch.sqrt((a["sigma"]**2).mean(0)+a["fee"].var(0,unbiased=False))
    return b,gap
def predict(x,actions,k,dev="cpu",bank=None,checks=False,batch=15):
    batch=max(1,batch)
    if bank is None and k in VARIANTS:bank=models(k,dev)
    v=[];g=0.
    for i in range(0,len(actions),batch):
        d=tensor({k:v[i:i+batch]for k,v in x.items()},dev)
        u=torch.as_tensor(actions[i:i+batch],dtype=torch.float32,device=dev)
        with torch.no_grad():p,err=score_pred(d,u,k,bank,checks and i==0)
        g=max(g,err)
        v.append({k:x.cpu().numpy()for k,x in p.items()})
    return {k:np.concatenate([p[k] for p in v])for k in v[0]},g
def metrics(q,e):
    bad=abs(q-e)*1.e3
    return dict(force_mN=bad[...,0].mean(),slide_mN=bad[...,1].mean(),lateral_um=bad[...,2:4].mean(),
            pressure_mN=bad[...,4].mean(),I_mA=bad[...,6:12].mean(),T_mNm=bad[...,12:18].mean(),
            Ipeak_mA=bad[...,18:24].mean(),Tpeak_mNm=bad[...,24:30].mean(),T1_mNm=bad[...,12].mean(),
            I6_mA=bad[...,11].mean(),shaft1_peak_mNm=bad[...,24].mean())
def inconsistent(z):
    # Mean magnitude <= RMS <= peak. The pressure trace is a residual; peaks are absolute.
    u=z[...,3:15];r=z[...,18:30];p=z[...,31:43]
    dx=np.maximum(abs(u)-r,r-p)
    return dict(pairs=dx.size,conflicts=int((dx>1.e-6).sum()),frac=float((dx>1.e-6).mean()),
                max_I_mA=1.e3*dx[...,:6].clip(0).max(),max_T_mNm=1.e3*dx[...,6:].clip(0).max())
def auc(truth,score):
    t=truth.ravel();n=int(t.sum())
    if n==0 or n==t.size:return ""
    return (rankdata(score.ravel())[t].sum()-n*(n+1)/2.)/(n*(t.size-n))
def grade_cal(out):
    a=dataset(range(len(FIT),len(FIT)+len(CAL)))
    x={k:a[k].reshape(-1,*a[k].shape[2:])for k in ("hist","base","learn","past","prefix","kernel","gradient","physical")}
    u=np.repeat(a["wire"],2,axis=0)
    states=[];cost=[];cons=[];gap=0.
    for k in EXTENDED:
        p,err=predict(x,u,k,checks=k in VARIANTS);gap=max(gap,err)
        q={t:b.reshape(len(CAL),2,*b.shape[1:])for t,b in p.items()}
        i=q["current"]-a["current"];e=q["effect"][:,:,1:]-a["effect"][:,:,1:]
        mae=lambda t:float(abs(t).mean()*1.e3)
        common=q["level"]-a["level"]
        states.append(dict(method=k,n=len(CAL),cut_force_mN=mae(i[:,:,-1,0]),cut_speed_mrad_s=mae(i[:,:,-1,1:7]),
           cut_shaft_mNm=mae(i[:,:,-1,7:]),hold_force_mN=mae(common[...,0]),change_force_mN=mae(e[...,0]),
           hold_T_mNm=mae(common[...,9:15]),change_T_mNm=mae(e[...,9:15]),T1_rms_change_mNm=mae(e[...,24]),
           packet_change_urad=1.e3*mae(e[...,49:55]),packet_change_mA=mae(e[...,55:61]),
           interaction_force_mN=mae(e[:,1,...,0]-e[:,0,...,0]),interaction_T_mNm=mae(e[:,1,...,9:15]-e[:,0,...,9:15])))
        for typ,arr in (("action",q["fee"]-a["fee"]),("integrated",q["power"]-a["fee"]),
                        ("interaction",np.diff(q["fee"]-a["fee"],axis=1))):
            cost.append(dict(method=k,kind=typ,n=len(CAL),**metrics(arr[:,:,1:],0.)))
        v=q["level"][:,:,None]+q["effect"]
        cons.append(dict(method=k,**inconsistent(v)))
    cons.append(dict(method="true_mean",**inconsistent(a["level"][:,:,None]+a["effect"])))
    for f,rows in (("state",states),("errors",cost),("consistency",cons)):export(out/(f+".csv"),rows)
    result(dict(n=len(CAL),methods=len(EXTENDED),causal=gap))
def sample(r,i):
    # Explicitly open only the observed features from the cross-replay. The same prefix is used by all candidates.
    d=read(r,i,[k for k in KEYS if k!="hist"])
    with np.load(verify(DIR/"tcfactor"/tag(r,i))/"factor.npz")as f:d["hist"]=f["features"]
    x=construct(d);q=plans(r,i)
    return x,q["alpha"],q["pred"]
def measurements(r,i):
    with np.load(verify(DIR/"tcexec"/tag(r,i))/"path.npz")as f:y=f["y"][:,::2]
    b=old(r,i)["y"][:,::2,:1]
    return y[...,READ],b[...,READ]
def forecast(out):
    d,a,prev=zip(*(sample(r,i)for r,i in DEV));x={k:np.concatenate([z[k]for z in d])for k in d[0]}
    u=np.concatenate(a)
    y={};g=0.
    for k in EXTENDED:
        p,e=predict(x,u,k,checks=k in VARIANTS);g=max(g,e)
        for name in ("fee","probability","sigma","power"):
            y[k+"_"+name]=p[name].reshape(len(DEV),3,*p[name].shape[1:])
        assert np.isfinite(p["fee"]).all()
    y["surrogate"]=np.stack(prev).mean(3)[...,:30]
    np.savez(out/"forecast.npz",**y)
    result(dict(n=len(DEV),causal=g,actions=len(KIND),methods=len(EXTENDED)))
def grade_dev(out):
    with np.load(dep("forecast")/"forecast.npz")as f:models=dict(f)
    a,b=map(np.stack,zip(*(measurements(r,i)for r,i in DEV)))
    y=a-b;z=y.mean(2)
    assert y.shape==(144,3,2,len(KIND),30)
    risks=[];scores=[];individual=[]
    for k in (*EXTENDED,"surrogate"):
        q=models["surrogate"]if k=="surrogate"else models[k+"_fee"]
        for group,sub in (("all",np.ones(len(DEV),bool)),("play",np.array([i%4==2 for r,i in DEV])),
                          ("reversal",np.array([i%4==3 for r,i in DEV]))):
            e=metrics(q[sub],z[sub])
            scores.append(dict(group=group,method=k,n=int(sub.sum()),kind="future_mean",**e))
            scores.append(dict(group=group,method=k,n=int(sub.sum()),kind="single_future",**metrics(q[sub,:,None],y[sub])))
        for j,(r,i)in enumerate(DEV):individual.append(dict(root=r,parent=i,method=k,**metrics(q[j],z[j])))
        for idx,level in enumerate((0.,.05)):
            hit=(a[... ,6:]>(1.+level)*b[...,6:]+1.e-7)
            d=q[...,6:]
            for version in (("value",)if k not in VARIANTS else ("value","classifier")):
                if version=="value":
                    # No true denominator at inference. Compare the signed increments with an ordinary warning.
                    row=d;warn=d>1.e-7
                else:
                    row=models[k+"_probability"][...,6:,idx]
                    warn=row>.5
                row=np.broadcast_to(row[:,:,None],hit.shape);warn=np.broadcast_to(warn[:,:,None],hit.shape)
                events=hit.any(-1);alarm=warn.any(-1)
                risks.append(dict(method=k,source=version,level=level,pairs=int(events.size),increased=int(events.sum()),
                       event_same=int((warn&hit).any(-1).sum()),warned=int(alarm.sum()),miss=int((events&~alarm).sum()),
                       false_alert=int((~events&alarm).sum()),true_channels=int(hit.sum()),channels_hit=int((warn&hit).sum()),
                       channels_false=int((warn&~hit).sum()),axis_auc=auc(hit,row),J1_auc=auc(hit[...,6],row[...,6])))
    for k,v in (("errors",scores),("risk",risks),("parents",individual)):export(out/(k+".csv"),v)
    result(dict(n=len(DEV),actions=len(KIND),pairs=int(np.prod(y.shape[:-1])),methods=len(EXTENDED)+1))
def plan():
    t=SOURCE+tuple(DIR/"tdteach"/chunk(i)/"done.json"for i in range(len(FIT),len(FIT)+len(CAL)))
    f=SOURCE+tuple(x for r,i in DEV for x in (asset(r,i),DIR/"tcplan"/tag(r,i)/"done.json",DIR/"tcfactor"/tag(r,i)/"done.json"))
    m=SOURCE+tuple(DIR/g/tag(r,i)/"done.json"for g in ("tcexec","tbref")for r,i in DEV)
    return dict(cal=Task("mx_tdcheck.py",("cal",),files=t),forecast=Task("mx_tdcheck.py",("forecast",),files=f),
                dev=Task("mx_tdcheck.py",("dev",),("forecast",),files=m))
if __name__=="__main__":
    setup(84685)
    dict(cal=grade_cal,forecast=forecast,dev=grade_dev)[sys.argv[1]](Path(os.environ["MX_OUT"]))
