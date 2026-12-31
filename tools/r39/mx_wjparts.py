"""Rebuild the matched held simulation and four issued actions. Diagnostic swaps never enter a controller."""
from mx_wjcontrol import F
from mx_wjcontrol import (GRID,tag,NAMES,OBS,QUERIES,DIR,verify,Task,dep,result,Path,np,json,os,sys,export,
                          episode,sw_sample,load_control,weigh,wrap)
from mx_flow import TOP
from mx_wdtrial import plant
from wa_metrics import comparison
N=4
IDX=[NAMES.index(z)for z in ("pre",*QUERIES)]
S=F+("mx_wjcontrol.py","mx_wjparts.py","wa_metrics.py",DIR/"wjcontrol/summary/done.json",TOP/"experiments/r39/wj_parts.md")
REGIMES=("both_predicted","true_level","true_effect","both_true")
def evidence(future,old,tape,move,base):
    # future: [5,64,49]. Within-slot root mean square and maxima are physical observations.
    n=len(OBS);first=future[0,25:];change=future[1:,25:]-first
    y=np.concatenate((tape[:,None],tape[:,None]+move),1)
    e=y-future[None,:,25:]
    identities=np.unique(base.reshape(5,-1),axis=0,return_index=True)[1]
    energies=[];metrics=[]
    for group in (np.arange(5),identities):
        for key,sub in (("command",slice(43,49)),("force",slice(0,1)),("current",slice(3,9)),("shaft",slice(9,15))):
            v=e[:,group,:,sub];shared=v.mean(1,keepdims=True)
            total=(v*v).mean((1,2,3));common=(shared*shared).mean((1,2,3))
            own=((v-shared)**2).mean((1,2,3))
            assert abs(total-own-common).max()<1.e-12
            energies.append(np.stack((total,common,own),-1))
    rms=np.r_[15,18:30];idx=np.r_[0,16:28]
    x=first[:,rms];d=change[:,:,rms]
    q=tape[:,:,rms];v=move[:,:,:,rms]
    pre=future[0,:25,30:43].max(0);truth=old[1:,idx]**2-old[:1,idx]**2
    tr=old[1:,np.r_[4,28:40]]-old[:1,np.r_[4,28:40]]
    # Difference of full-window mean squares. The entire prefix cancels exactly.
    effect=lambda a,b:((2.*a*b+b*b).sum(-2)/64.)
    gap=float(abs(effect(x,d)-truth).max())
    A=q-x;D=v-d
    one=effect(q[:,None],v)-truth
    terms=np.stack(((2.*A[:,None]*d).sum(-2),(2.*(x+d)*D).sum(-2),
               (2.*A[:,None]*D).sum(-2),(D*D).sum(-2)),1)/64.
    closure=float(abs(one-terms.sum(1)).max())
    for level,inc in ((False,False),(True,False),(False,True),(True,True)):
        a=np.broadcast_to(x,q.shape)if level else q
        b=np.broadcast_to(d,v.shape)if inc else v
        sq=effect(a[:,None],b)
        ref=old[0,idx]
        dx=np.sqrt(np.maximum(0.,ref**2+sq))-ref
        true=old[1:,idx]-ref
        Z=np.broadcast_to(first[None,:,30:43],(n,39,13))if level else tape[:,:,30:43]
        G=np.broadcast_to(change[None,:,:,30:43],(n,4,39,13))if inc else move[:,:,:,30:43]
        peak=np.maximum((Z[:,None]+G).max(-2),pre)-np.maximum(Z.max(-2)[:,None],pre)
        if level and inc:gap=max(gap,float(abs(peak-tr).max()),float(abs(dx-true).max()))
        def avg(a):return a.reshape(n,-1).mean(1)
        smooth=dx[:,:,1:]>1.e-7;top=peak[:,:,1:]>1.e-7
        a0=true[:,1:]>1.e-7;b0=tr[:,1:]>1.e-7
        pred=smooth.any(-1)|top.any(-1);tested=a0.any(-1)|b0.any(-1)
        values=[avg(abs(dx[...,0]-true[...,0]))*1.e3,avg(abs(dx[...,1:7]-true[...,1:7]))*1.e3,
              avg(abs(dx[...,7:]-true[...,7:]))*1.e3,avg((dx[...,0]<-1.e-7)!=(true[...,0]<-1.e-7)),
              avg(a0!=smooth),avg(b0!=top),avg(pred!=tested),avg(~pred&tested),avg(pred&~tested),
              avg(((sq+ref**2)<0.))]
        metrics.append(np.stack(values,-1))
    return np.stack(energies,1),np.stack(metrics,1),gap,closure
def subject(r,i):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    k=tag(r,i);q=dict(np.load(verify(DIR/"wjcontrol"/k)/"sealed.npz"))
    old=np.load(verify(DIR/"wjcontrol"/("x"+k))/"actual.npz")["y"][:,:,IDX]
    counts=0;l=[];v=[];closure=error=0.
    for h,w in enumerate(ws):
        z=q["actions"][h,IDX];tap=q["tap"][h,IDX];assert (tap==tap[0]).all()
        for j,(rep,den)in enumerate(((0,2),(0,4),(1,2),(1,4))):
            tracks=[];cache={}
            for a,u in enumerate(z):
                if u.tobytes()not in cache:
                    f=episode(s,m,w[0],r,i,int(tap[0]),wrap(u),sub=den,rep=rep)
                    if not cache:cmd=f["cmd"][:30]
                    np.testing.assert_array_equal(f["cmd"][:30],cmd)
                    cache[u.tobytes()]=f;counts+=1
                f=cache[u.tobytes()]
                error=max(error,float(abs(f["y"]-old[h,j,a]).max()));tracks.append(f["trace"])
            b,g,e,t=evidence(np.stack(tracks),old[h,j],q["forecast"][h].astype(float),q["delta"][h].astype(float),z)
            l.append(b);v.append(g);error=max(error,e);closure=max(closure,t)
    plant.robot.cache_clear()
    assert max(error,closure)<1.e-7,(error,closure)
    return np.mean(l,0),np.mean(v,0),counts,error,closure
def work(j,out):
    a,b,c,d,f=zip(*(subject(r,i)for r,i in GRID[j:j+N]))
    np.savez(out/"scores.npz",energy=a,performance=b)
    result(dict(start=j,n=N,calls=sum(c),gap=max(d),closure=max(f)))
def close(out):
    records=[];x=[]
    for j in range(0,144,N):
        p=dep(str(j));records.append(json.loads((p/"result.json").read_text()));x.append(dict(np.load(p/"scores.npz")))
    a,b=[np.concatenate([v[k]for v in x])for k in ("energy","performance")]
    fields=("force_mN","current_mA","shaft_mNm","force_sign","motor_sign","peak_sign","any_sign","miss","false","negative_square")
    names=[s+"_"+t for s in ("slots","unique")for t in ("command","force","current","shaft")]
    t=np.arange(144)
    rows=[];data=[];ci=[]
    for g,i in (("all",t),("known",t[t%4<2]),("unseen",t[t%4>=2])):
        n=len(i)
        rng=np.random.default_rng(65234)
        W=np.hstack([rng.multinomial(n//2,np.full(n//2,2./n),size=10000)for _ in range(2)])/n
        for j,m in enumerate(OBS):
            E=a[i,j].mean(0)
            fractions=(W@a[i,j,:,1])/np.maximum(W@a[i,j,:,0],1.e-20)
            bounds=np.quantile(fractions,[.025,.975],axis=0)
            for u,h in enumerate(names):
                rows.append(dict(group=g,model=m,metric=h,n=n,total=E[u,0],common=E[u,1],specific=E[u,2],
                        share=E[u,1]/E[u,0],low=bounds[0,u],high=bounds[1,u]))
            for v,k in enumerate(REGIMES):
                data.append(dict(group=g,model=m,intervention=k,n=n,**dict(zip(fields,b[i,j,v].mean(0)))))
                if not v:continue
                q=b[i,j,v]-b[i,j,0];z=np.quantile(W@q,[.025,.975],axis=0)
                for h,f in enumerate(fields):
                    ci.append(dict(group=g,model=m,intervention=k,metric=f,n=n,delta=q[:,h].mean(),
                       low=z[0,h],high=z[1,h],improved=(q[:,h]<-1.e-10).sum(),lost=(q[:,h]>1.e-10).sum()))
    for k,v in (("energy",rows),("effects",data),("pairs",ci)):export(out/(k+".csv"),v)
    result(dict(n=144,methods=len(OBS),actions=4,logical=144*12*5,calls=sum(r["calls"]for r in records),
         gap=max(r["gap"]for r in records),closure=max(r["closure"]for r in records)))
def plan():
    q={}
    for j in range(0,144,N):
        p=tuple(DIR/"wjcontrol"/(v+tag(r,i))/"done.json"for r,i in GRID[j:j+N]for v in ("","x"))
        q[str(j)]=Task("mx_wjparts.py",(j,),files=S+p)
    q["summary"]=Task("mx_wjparts.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(int(sys.argv[1]),out)
