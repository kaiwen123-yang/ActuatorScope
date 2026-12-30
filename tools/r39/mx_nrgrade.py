"""Calibration uses only 4050012. Lock one cutoff per model and score the same 4050013 commands."""
from nr_model import *
from mx_flow import verify
FITFILES=TRAIN+("mx_nrfit.py","lh_risk.py","mx_lhrisk.py",DIR/"nrfit/summary/done.json")
ALL_KEYS=("lh","lh_local",*VARIANTS)
def prior(d,name="aware"):
    a=signals(d)
    return np.stack([risk(a,*load_rise(name,s))[0]for s in (44101,44102,44103)]).mean(0)
def predictions(part,d):
    scores={"lh":prior(d),"lh_local":prior(d,"relative")};components={}
    for k in VARIANTS:
        with np.load(verify(DIR/"nrfit"/("pred_"+k))/(part+".npz"))as v:
            scores[k]=v["prob"].mean(0);components[k]=v["quant"].mean(0)
    return scores,components
def rates(flag,truth,active):
    is_up=truth>DRY
    use=active[:,None,:,None]
    alarm=flag[:,None]
    total=lambda q:q.reshape(len(q),-1).sum(1)
    pos=is_up&use;neg=(~is_up)&use
    miss=total(pos&~alarm);fp=total(neg&alarm);a=total(pos);b=total(neg)
    ok=(a>0)&(b>0)
    return np.column_stack([miss/a.clip(1),fp/b.clip(1),a,b,miss,fp,ok])
def changes(labels):
    v=labels["y"]
    return v[:,:,:,16:40]-v[:,:,:1,16:40]
def calibrate(out):
    setup(45100);d=load_data("cal");y=changes(load_data("cal",True))
    scores,_=predictions("cal",d)
    active=d["gain"]>0.
    base=rates(scores["lh"][...,2]>.32,y,active)
    anchor=base[base[:,-1]>0,:2].mean(0)
    cuts=np.arange(1,199)/200.
    rows=[];table={}
    for k in ALL_KEYS:
        stat=[]
        for c in cuts:
            r=rates(scores[k][...,2]>c,y,active)
            stat.append(r[r[:,-1]>0,:2].mean(0))
        stat=np.stack(stat)
        # Guard against improving one error at unrestricted cost to the other.
        for rule,idx in (("ratio",int(np.argmin((stat/anchor).max(-1)))),
                         ("balanced",int(np.argmin(stat.sum(1)))),
                         ("same_alarm",int(np.argmin(abs(stat[:,1]-anchor[1])))),
                         ("low",int(np.argmin(abs(stat[:,1]-.15))))):
            cut=float(cuts[idx]);miss,alarm=stat[idx]
            rows.append(dict(method=k,rule=rule,cut=cut,miss=miss,alarm=alarm))
            table[k+"_"+rule]=cut
    table["lh_frozen"]=.32
    export(out/"operating.csv",rows)
    result(dict(root=DATA["cal"][0],cuts=table,reference=anchor.tolist()))
def rank_score(p,y,active):
    hit=y>DRY
    # Match motor, metric, independent physical system and noise stream. Only vary candidate.
    pos=hit&active[:,None,:,None];neg=(~hit)&active[:,None,:,None]
    comp=pos[:,:,:,None,:]&neg[:,:,None,:,:]
    val=p[:,:,None,:]-p[:,None,:,:]
    credit=(((val>0)+.5*(val==0))[:,None]*comp).sum((2,3))
    den=comp.sum((2,3));ok=den>0
    avg=(credit/den.clip(1)).sum((1,2))/ok.sum((1,2)).clip(1)
    return avg,ok.sum((1,2))
def report(out):
    setup(45100);d=load_data("dev");scores,components=predictions("dev",d)
    t=load_data("dev",True);y=changes(t);active=d["gain"]>0.
    cuts=json.loads((dep("calibrate")/"result.json").read_text())["cuts"]
    readings=[];channels=[];tests=[];pairs=[];by={};ranked=[];decomp=[]
    for panel,use in (("accepted",active),("raw",(abs(d["moves"]).max((2,3))>1.e-10)&(np.arange(len(NAMES))>=K_DEPLOY))):
        for k in ALL_KEYS:
            p=scores[k][...,2]
            u,n=rank_score(p,y,use)
            levels=[(r,cuts[k+"_"+r])for r in ("ratio","balanced","same_alarm","low")]
            if k=="lh":levels.append(("frozen",.32))
            for group,ix in (("all",np.arange(len(y))),("unseen",np.flatnonzero(t["parent"]%4>=2))):
                elig=ix[n[ix]>0]
                ranked.append(dict(panel=panel,group=group,method=k,n=len(ix),parents=len(elig),rankable=int(n[ix].sum()),
                     auc=u[elig].mean()))
                for rule,cut in levels:
                    alarm=p[ix]>cut
                    z=rates(alarm,y[ix],use[ix]);v=z[z[:,-1]>0]
                    m,f=v[:,:2].mean(0);a,b,fn,fp=z[:,2:6].sum(0).astype(int)
                    readings.append(dict(panel=panel,group=group,method=k,rule=rule,cut=cut,n=len(ix),eligible=len(v),
                      active=int(use[ix].sum()),miss=m,alarm=f,balanced=1.-(m+f)/2,positive=a,other=b,missed=fn,false_count=fp))
                    if panel=="accepted":
                        by[group,k,rule]=(z,u[ix],n[ix])
                    if group=="all"and panel=="accepted"and (rule=="ratio"or rule=="frozen"):
                        for col in range(24):
                            q=rates(alarm[...,col:col+1],y[ix,...,col:col+1],use[ix])
                            a,b,fn,fp=q[:,2:6].sum(0).astype(int)
                            channels.append(dict(method=k,rule=rule,axis=1+col%6,
                             measure=("rms_A","rms_Nm","peak_A","peak_Nm")[col//6],positive=a,other=b,missed=fn,false_count=fp))
        parts=t["exact"]
        true=t["y"];f=diagnostic(parts,true[:,:,:1],true)
        active0=use[:,None,:,None]
        for j,name in enumerate(("current","shaft")):
            v=slice(6*j,6*j+6);fields={key:int((x[...,v]&active0).sum())for key,x in f.items()}
            decomp.append(dict(panel=panel,quantity=name,n=len(y),entries=int(use.sum())*3*6,**fields,
                  coarse_mismatch=int(((f["rms_up"][...,v]!=f["pooled"][...,v])&active0).sum())))
    for group in ("all","unseen"):
        for ref,rule in (("lh","frozen"),("lh","ratio"),("direct","ratio"),("energy","ratio"),
                         ("peak","ratio"),("coarse","ratio"),("gru","ratio")):
            z,u,n=by[group,"parts","ratio"];w,b,_=by[group,ref,rule]
            mask=z[:,-1]>0
            for label,a in (("miss",(z-w)[mask,0]),("alarm",(z-w)[mask,1]),("balanced_error",(z-w)[mask,:2].mean(1)),
                          ("auc",(u-b)[n>0])):
                tests.append((dict(group=group,method="parts",reference=ref,rule=rule,metric=label),a))
    for row,a in tests:
        h=student.ppf(1.-.025/len(tests),len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
        pairs.append(dict(**row,n=len(a),delta=a.mean(),lo=a.mean()-h,hi=a.mean()+h,lower=int((a<0).sum())))
    raw=t["exact"][:,:,:,:,:4];errs=[]
    for k,pred in components.items():
        for i,label in enumerate(("cross","response","incumbent","switch")):
            for j,name in enumerate(("current","shaft")):
                use=active[:,None,:,None];sl=slice(j*6,j*6+6)
                diff=abs(pred[:,None,:,sl,i]-raw[:,:,:,sl,i])
                a=(diff*use).sum((1,2,3))/(active.sum(1)*18).clip(1)
                errs.append(dict(method=k,component=label,quantity=name,n=len(a),mae=a.mean()))
    for file,table in (("scores",readings),("axes",channels),("identity",decomp),("pairs",pairs),("rank",ranked),("component",errs)):
        export(out/(file+".csv"),table)
    result(dict(n=len(y),seed=4050013,methods=ALL_KEYS,tests=len(pairs),seeds=SEEDS,eligible=int(active.sum())))
def plan():
    verify_graph("nrfit",True)
    return dict(calibrate=Task("mx_nrgrade.py",("cal",),files=FITFILES),summary=Task("mx_nrgrade.py",("summary",),("calibrate",)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="cal":calibrate(out)
    else:report(out)
