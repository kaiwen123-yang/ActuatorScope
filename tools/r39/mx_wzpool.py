"""Compare only methods actually shared by independently generated development panels.
Repeated sensor futures, policy variants and substeps do not create new parents."""
from mx_wdtrial import (ALL as WD,TRAIN,DIR,Task,dep,verify,result,sw_sample,load,gate_model,setup,system,prior,
    step,smaller,inputs,predict,tag,tables,adjust,export,packseq,np,json,os,sys,Path)
from mx_wgtrial import NAMES as WG
from mx_wjtrial import OPTIONS as WJ
from mx_wmtrial import OPTIONS as WM
from mx_wutrial import OPTIONS as WU
from mx_wytrial import OPTIONS as WY
from mx_wjcontrol import NAMES as JC
from mx_wkcontrol import LABELS as WK
from mx_wocorrect import NAMES as WO
from mx_wocenter import label
from mx_qxscore import scorevals
from dx_contactctl import joint_contact
from mx_wkpool import performance
SPECS={422:("wdtrial",WD,"joint"),425:("wgtrial",WG,"hold_risk"),426:("wjtrial",WJ,"previous"),
       428:("wmtrial",WM,"late_risk"),429:("wutrial",WU,"previous"),432:("wytrial",WY,"previous"),
       435:("wjcontrol",JC,"previous"),437:("wkcontrol",WK,"previous"),438:("wocorrect",WO,"previous")}
ROW=("hold","field","short","wide","nr","WY","slope","WJ")
S=tuple(dict.fromkeys(TRAIN+("mx_wzpool.py","mx_wgtrial.py","mx_wjtrial.py","mx_wmtrial.py","mx_wutrial.py",
   "mx_wytrial.py","mx_wjcontrol.py","mx_wkcontrol.py","mx_wocorrect.py","mx_wocenter.py","mx_wkpool.py")))
def cases(k):return [(k*10000+h,i)for h in (31,32)for i in range(72)]
def reference(k):
    g,keys,field=SPECS[k]
    names=["hold",field,"late_short"if k==428 else None if k==438 else"short"]
    names+=["wide"if "wide"in keys else None,"nr"if "nr"in keys else None]
    names+=["primary"if k==432 else"wy"if k in (435,437)else None,
            "wy_slope"if k==435 else"slope"if k in (432,437)else None,
            "joint"if k==435 else"common"if k==437 else"projected"if k==438 else None]
    assert len(names)==len(ROW)
    return {v:keys.index(q)for v,q in zip(ROW,names)if q is not None}
def locations(k,r,i):
    g=SPECS[k][0];t=tag(r,i)
    if k==438:
        j=(r%100-31)*72+i
        return DIR/"wocenter"/label(j//3*3),DIR/g/t
    return DIR/g/t,DIR/g/(("v"if k==425 else"x")+t)
def read(k,r,i):
    p,b=map(verify,locations(k,r,i));keys=reference(k)
    ix=list(keys.values());t=(r%100-31)*72+i
    if k==438:
        obj=np.load(p/"plans.npz")
        assert not obj["tap"][t%3].any()
        motion=obj["z"][t%3,:,0]
        score=np.load(b/"test.npz")["y"]
    elif k in (425,428):
        u=np.load(p/("ready.npz"if k==425 else"planned.npz"))
        assert not u["u"][:,ix].any()
        motion=u["z"][:,keys["field"]]
        score=np.load(b/("actual.npz"if k==425 else"scored.npz"))["y"]
    else:
        v=np.load(p/("sealed.npz"if k==435 else"locked.npz"))
        assert not v["tap"][:,ix].any()
        motion=v["actions"][:,keys["field"]]
        score=np.load(b/("actual.npz"if k==435 else"scored.npz"))["y"]
    assert score.shape==(3,4,len(SPECS[k][1]),40)and not motion[:,:5].any()
    return motion,score[:,:,ix]
def panel(k,out):
    m,ws,n,reader,B,C=setup();f=load("joint");q=[];g=[]
    for r,i in cases(k):
        z,y=read(k,r,i)
        if i in (1,14,39,60):
            h=(i+int(r%10))%3;w=ws[h][0];s=sw_sample(r,i)
            ctx,H,b,c,obs=system(s,m,w,r,i,0,n,reader,B,C)
            A,d,err,base=prior(ctx,b,c)
            full,_=step(ctx,b,c,A,d,predict(inputs(ctx[-1]),f)[0,0])
            motion=smaller(ctx,full,.65)
            g.append(abs(z[h]-motion).max())
            if "short"in reference(k):
                a0,b0=map(verify,locations(k,r,i))
                slot=reference(k)["short"]
                if k in (425,428):u=np.load(a0/("ready.npz"if k==425 else"planned.npz"))["z"][h,slot]
                else:u=np.load(a0/("sealed.npz"if k==435 else"locked.npz"))["actions"][h,slot]
                g.append(abs(u-smaller(ctx,base,.36)).max())
        q.append(y)
    assert max(g)<1.e-8,(k,max(g))
    np.savez(out/"panel.npz",scores=q)
    result(dict(panel=k,checks=len(g),gap=max(g),n=len(q),mapping=reference(k)))
def selections(rootset):
    n=len(rootset)*144
    a=np.arange(n);g={"all":a,"known":a[a%4<2],"unseen":a[a%4>=2]}
    for i,v in enumerate(("memory","rate","play","reversal")):g[v]=a[a%4==i]
    return g
def weighted(x,ids,roots,seed):
    assert len(ids)%roots==0
    m=len(ids)//roots;rng=np.random.default_rng(seed)
    data=x[ids].reshape(len(ids),-1)/len(ids)
    draws=[]
    for _ in range(24):
        w=np.hstack([rng.multinomial(m,np.full(m,1./m),size=500)for j in range(roots)])
        draws.append(w@data)
    return np.quantile(np.vstack(draws),[.025,.975],axis=0).reshape(2,*x.shape[1:])
def analysis(data):
    records=[];counts=[];rows=[];fail=[]
    for k,y in data.items():
        q=scorevals(y,y[:,:,:,:1])
        for h,m in enumerate(reference(k)):
            if m=="hold":continue
            for label0,sl in (("all",slice(None)),("a",slice(0,72)),("b",slice(72,None))):
                records.append(dict(panel=k,root=label0,method=m,n=len(y[sl]),**{v:int(q[v][sl,h].sum())for v in
                 ("joint","large","task","over5","effort")},gain_mN=q["slide_N"][sl,h].mean()*1000.))
    for method in ROW[2:]:
        panels=[k for k in SPECS if method in reference(k)]
        selection=np.concatenate([data[k][:,:,:,[0,1,list(reference(k)).index(method)]]for k in panels])
        values=scorevals(selection,selection[:,:,:,:1]);fields=("joint","task","large","over5","effort","slide_N","full_N")
        v=np.stack([values[k]for k in fields],-1).astype(float)
        delta=v[:,2]-v[:,1]
        for group,ids in selections(panels).items():
            n=len(ids);limits=weighted(delta,ids,2*len(panels),65504)
            for h,m in ((1,"field"),(2,method)):
                counts.append(dict(comparison=method,method=m,group=group,n=n,**{k:int(v[ids,h,i].sum())for i,k in enumerate(fields[:5])},
                               gain_mN=v[ids,h,5].mean()*1000.))
            for j,f in enumerate(fields):
                x=delta[ids,j]
                rows.append(dict(method=method,reference="field",group=group,metric=f,panels="|".join(map(str,panels)),
                    n=n,delta=x.mean(),low=limits[0,j],high=limits[1,j],lower=(x< -1.e-10).sum(),higher=(x>1.e-10).sum()))
        if method!="short":continue
        T=selection[:,:,:,1:]-selection[:,:,:,:1]
        bad=T[...,16:].max((1,2))>1.e-7
        for h,label0 in enumerate(("field","short")):
            channels=("Irms","Trms","Ipeak","Tpeak")
            task=values["task"][:,h+1]
            for group,ids in selections(panels).items():
                b=bad[ids,h];Q=task[ids];v=b.sum(1)
                assert int((Q&(v==0)).sum())==int(values["joint"][ids,h+1].sum())
                for j in range(24):
                    fail.append(dict(method=label0,group=group,channel=channels[j//6],axis=1+j%6,
                           n=len(ids),task=Q.sum(),joint=(Q&(v==0)).sum(),one=(Q&(v==1)).sum(),
                           multiple=(Q&(v>1)).sum(),affected=(Q&b[:,j]).sum(),single=(Q&b[:,j]&(v==1)).sum()))
    return records,counts,rows,fail
def summary(out):
    data={};items=[]
    for k in SPECS:
        p=dep(str(k));items.append(json.loads((p/"result.json").read_text()));data[k]=np.load(p/"panel.npz")["scores"]
    a,b,c,d=analysis(data)
    for name,rows in (("panels",a),("common",b),("paired",c),("limiting",d)):export(out/(name+".csv"),rows)
    result(dict(n=sum(v["n"]for v in items),panels=len(items),checks=sum(v["checks"]for v in items),max_gap=max(v["gap"]for v in items)))
def plan():
    q={}
    for k in SPECS:
        src=set(p/"done.json"for r,i in cases(k)for p in locations(k,r,i))
        q[str(k)]=Task("mx_wzpool.py",(k,),files=S+tuple(sorted(src)))
    q["summary"]=Task("mx_wzpool.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summary(out)
    else:panel(int(sys.argv[1]),out)
