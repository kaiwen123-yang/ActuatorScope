"""Three disjoint device panels. Do not reinterpret new meter draws as independent devices."""
from mx_wkmore import (DIR,verify,tag,info,CORE,CASES,SOURCES,LONG,oldcode,joint_contact,scorevals,locked,
   np,os,sys,Path,Task,result,json,export,precommit,gate_model,sw_sample,load_control,weigh)
PANELS=(*CORE,"rank")
def gather():
    initial=[];fresh=[];taps=[]
    for r,i in CASES:
        z,t,y=locked(r,i)
        if (r,i)in LONG:
            p=verify(DIR/"wgrepeat"/oldcode(r,i,2))
            d=np.load(p/"grid.npz")
            keys=d["methods"].tolist()
            b=d["y"][:,:,[keys.index(a)for a in ("hold","wide","hold_read","short","hold_risk")]]
        else:
            p=verify(DIR/"wkmore"/tag(r,i))
            b=np.load(p/"future.npz")["y"]
        assert b.shape==(8,6,len(t[0]),40)
        if len(t[0])==5:
            # Deliberate missing branch. Not included in any rank analysis.
            y=np.concatenate((y,np.full_like(y[:,:,:1],np.nan)),axis=2)
            b=np.concatenate((b,np.full_like(b[:,:,:1],np.nan)),axis=2)
        initial.append(y);fresh.append(b);taps.append(int((t[:,2]>0).sum()))
    return np.stack(initial),np.stack(fresh),sum(taps)
def performance(x,f):
    assert np.isfinite(x).all()and np.isfinite(f).all()
    res=scorevals(x,x[:,:,:,:1]);q=joint_contact(f,f[:,:,:,:1]);gain=f[:,:,:,:1,1]-f[...,1]
    ok=q["joint"].all(2);large=(q["joint"]&(gain>.01)).all(2)
    assert np.all(res["joint"]<=res["task"])
    return dict(nominal=res["joint"],task12=res["task"],large12=res["large"],high12=res["over5"],
           initial_rate=res["joint"].astype(float),opportunities=ok.sum(1),all8=ok.all(1),all10=ok.all(1)&res["joint"],
           large8=large.all(1),large10=large.all(1)&res["large"],high8=q["over5"].any((1,2)),
           full_rate=ok.mean(1),task_rate=q["task"].all(2).mean(1),large_rate=large.mean(1),severe=q["over5"].any(2).mean(1),
           mean_N=gain.mean((1,2)),worst_N=gain.min((1,2)))
def report(out):
    x,f,q=gather();n=len(x);assert n==432
    m=load_control(["fuse"]);ws=weigh();gate=gate_model();triggers=0
    for r,i in LONG:
        s=sw_sample(r,i)
        triggers+=sum(int(precommit(s,m,w[0],r,i,gate)[0][-1])for w in ws)
    a=json.loads((verify(DIR/"wkmore/summary")/"result.json").read_text())
    t=np.array(CASES)
    i=np.arange(n)
    groups={"all":i,"fit":i[i%4<2],"new":i[i%4>=2]}
    for k,g in enumerate(("memory","rate","play","reversal")):groups[g]=i[i%4==k]
    for k in (422,425,426):groups[str(k)]=i[t[:,0]//10000==k]
    for root in np.unique(t[:,0]):groups[str(root)]=i[t[:,0]==root]
    rows=[];pairs=[];rng=np.random.default_rng(63312)
    for group,J in groups.items():
        count=6 if np.all(t[J,0]//10000==426)else 5
        labels=PANELS[:count]
        v=performance(x[J,:,:,:count],f[J,:,:,:count])
        for j,name in enumerate(labels):
            r=dict(group=group,method=name,n=len(J),events=len(J)*8)
            for k,z in v.items():
                a0=z[:,j]
                r[k]=a0.sum()if a0.dtype==bool or k=="opportunities"else a0.mean()
            rows.append(r)
        if group not in ("all","new","fit","422","425","426"):continue
        weights=np.zeros((16000,len(J)))
        for root in np.unique(t[J,0]):
            z=np.flatnonzero(t[J,0]==root);w=len(z)
            weights[:,z]=rng.multinomial(w,np.full(w,1./w),size=len(weights))/len(J)
        combos=[("field",b)for b in ("wide","original","short")]
        if count==6:combos.append(("rank","field"))
        for main,ref in combos:
            for k in ("initial_rate","task_rate","full_rate","large_rate","severe","mean_N","all8","all10","high8"):
                h=v[k];d=h[:,labels.index(main)].astype(float)-h[:,labels.index(ref)].astype(float)
                lo,hi=np.quantile(weights@d,[.025,.975])
                pairs.append(dict(group=group,method=main,ref=ref,metric=k,n=len(J),delta=d.mean(),low=lo,high=hi,
                    higher=(d>1.e-7).sum(),lower=(d< -1.e-7).sum()))
    export(out/"results.csv",rows);export(out/"effects.csv",pairs)
    result(dict(n=n,panels=3,conditions=len(CASES)*8,taps=q,passive_gate_mismatch=triggers+a["disagreement"],
       new_runs=a["calls"],reused=len(LONG),gap=a["gap"],movement_gap=a["delta"]))
def plan():
    f=SOURCES+("mx_wgrepeat.py","mx_wkmore.py",DIR/"wkmore/summary/done.json",DIR/"wgrepeat/summary/done.json")
    for r,i in CASES:
        a,b,_=info(r,i)
        c=DIR/"wgrepeat"/oldcode(r,i,2)if (r,i)in LONG else DIR/"wkmore"/tag(r,i)
        f=f+(a/"done.json",b/"done.json",c/"done.json")
    return {"summary":Task("mx_wkpool.py",files=f)}
if __name__=="__main__":report(Path(os.environ["MX_OUT"]))
