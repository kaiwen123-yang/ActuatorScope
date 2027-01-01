"""Verify all branches relative to both independently executed references. No outcome-dependent tuning."""
from mx_ueexec import *
from mx_ueplan import LABELS
from dx_contactctl import joint_contact
from scipy.stats import binomtest
from qx_stats import export
PRIMARY=("coarse","learned_selected","old_only")
VERSIONS=(*PRIMARY,"native","late","rolling","strict","expanded","direction_only","reserve","wa","short")
pairs=tuple(("dual",k)for k in VERSIONS)+(("rolling","late"),("native","rolling"),("old_only","direction_only"),("reserve","coarse"),("expanded","coarse"))
def plan():
    f=EF+("mx_uegrade.py","qx_stats.py",DIR/"ueexec/summary/done.json",*(asset(k,r,i)for r,i in POP for k in ("ueplan","ueexec")))
    return {"summary":Task("mx_uegrade.py",files=f)}
def get(r,i):
    rows={}
    for g,f in (("ueplan","plan.npz"),("ueexec","real.npz")):
        with np.load(verify(asset(g,r,i).parent)/f)as d:
            for k in d.files:
                if k not in ("wire","moves","prefix"):rows[g+k]=d[k]
    return rows
def intervals(diff,I):
    rng=np.random.default_rng(73251)
    x=np.array(POP)[:,0];v=np.zeros(8192)
    for r in np.unique(x[I]):
        d=diff[I[x[I]==r]]
        v+=d[rng.integers(0,len(d),(len(v),len(d)))].sum(1)
    return np.quantile(v/len(I),[.025,.975])
def risk(q):
    return (q>1.e-7).any(-1)
def report(data,out):
    a=lambda k:data["ueplan"+k]
    b=lambda k:data["ueexec"+k]
    y=b("y");assert y.shape==(144,12,len(ALL),40)
    h=y[:,:,:1];d=y-h;s=joint_contact(y,h)
    active=a("role")>0;g=-1000.*d[...,1];over=d[...,16:]
    z=dict(force=s["force"].all(1),kinematic=s["kinematic"].all(1),task=s["task"].all(1),
        rms=(s["task"]&~risk(over[...,:12])).all(1),peak=(s["task"]&~risk(over[...,12:])).all(1),
        joint=s["joint"].all(1),large=(s["joint"]&(g>10.)).all(1),high=s["over5"].any(1))
    assert np.array_equal(z["joint"],z["rms"]&z["peak"])
    print("full systems",z["joint"].sum(0),flush=True)
    rows=[];tests=[];records=[];qholm=[];ledger=[];diag=[];alarm=[]
    r,i=np.array(POP).T;subjects={"all":np.arange(len(y)),"play":np.flatnonzero(i%4==2),"reversal":np.flatnonzero(i%4==3)}
    subjects.update({str(k):np.flatnonzero(r==k)for k in np.unique(r)})
    error=over/np.maximum(h[...,16:],1.e-12)
    for j,k in enumerate(ALL):
        for m,(root,parent)in enumerate(POP):
            records.append(dict(root=root,parent=parent,method=k,**{f:int(v[m,j])for f,v in z.items()},
              cells=int(s["joint"][m,:,j].sum()),slide_mN=g[m,:,j].mean(),min_mN=g[m,:,j].min(),
              worst_pct=100.*error[m,:,j].max()))
            if z["high"][m,j]:
                l,c=np.unravel_index(error[m,:,j].argmax(),error[m,:,j].shape)
                alarm.append(dict(root=root,parent=parent,method=k,history=l//4,repeat=l%4//2,density=(2,4)[l%2],
                   channel=("I_rms","T_rms","I_peak","T_peak")[c//6]+str(c%6+1),old_milli=h[m,l,0,16+c]*1000.,
                   new_milli=y[m,l,j,16+c]*1000.,pct=100.*error[m,l,j,c]))
    for group,I in subjects.items():
        for j,k in enumerate(ALL):
            rows.append(dict(group=group,method=k,n=len(I),**{f:int(v[I,j].sum())for f,v in z.items()},
                   cells=int(s["joint"][I,:,j].sum()),slide_mN=g[I,:,j].mean(),force_mN=-1000.*d[I,:,j,0].mean(),
                   best_mN=g[I,:,j].min(1).max(),worst_pct=100.*error[I,:,j].max()))
        for l,q in pairs:
            j,k=ALL.index(l),ALL.index(q)
            for field,m in (("joint",z["joint"]),("task",z["task"]),("large",z["large"]),("high",z["high"]),("slide_mN",g.mean(1))):
                diff=m[:,j].astype(float)-m[:,k];u=int((diff[I]>0).sum());v=int((diff[I]<0).sum())
                lo,hi=intervals(diff,I)if field in ("joint","slide_mN")else ("","")
                p=(binomtest(u,u+v).pvalue if u+v else 1.)if field!="slide_mN"else""
                t=dict(group=group,left=l,right=q,metric=field,n=len(I),delta=diff[I].mean(),higher=u,lower=v,p=p,low=lo,high=hi,holm="")
                if group=="all"and l=="dual"and q in PRIMARY and field=="joint":qholm.append(t)
                tests.append(t)
        pred_sq=a("remaining")[I]<0
        truth_sq=b("left")[I]<0
        pred_peak=a("past")[I,:,1:]>a("natural")[I,:,18:]+1.e-7
        real_peak=b("earlier")[I]>y[I,:,0,28:]+1.e-7
        for label,U,V in (("squared",pred_sq,truth_sq),("peak",pred_peak,real_peak),("either",pred_sq|pred_peak,truth_sq|real_peak)):
            for col in range(-1,12):
                A=U.any(2)if col<0 else U[:,:,col];B=V.any(2)if col<0 else V[:,:,col]
                ledger.append(dict(group=group,metric=label,channel="any"if col<0 else ("I"if col<6 else"T")+str(1+col%6),
                  n=len(I),cells=A.size,pred=int(A.sum()),actual=int(B.sum()),lost=int(B.any(1).sum()),miss=int((B&~A).sum()),false_alarm=int((~B&A).sum())))
        for j,k in enumerate(NAMES):
            m=ALL.index(k);block=b("dual_violation")[I,:,j];old=b("tail_increase")[I,:,j]
            drop=active[I,:,j]
            lvl=y[I,:,m,16:];base=y[I,:,0,16:];pred=a("estimated")[I,:,j,6:]
            allowed=a("limit")[I,:,6:];expected=risk(pred-allowed)
            diag.append(dict(group=group,method=k,n=len(I),active=int(drop.sum()),parents=int(drop.any(1).sum()),
                  natural_rise=int(risk(lvl-base).sum()),old_rise=int(old.sum()),both_pass=int((~block).sum()),
                  full_dual=int((~block).all(1).sum()),predicted_violate=int(expected.sum()),
                  missed=int((~expected&block).sum()),false_alarm=int((expected&~block).sum()),
                  tightened=int(((a("limit")[I,:,6:]<a("old")[I,:,6:]-1.e-7).any(-1)).sum())))
    assert len(qholm)==len(PRIMARY);x=0.
    for j,v in enumerate(sorted(qholm,key=lambda t:t["p"])):
        x=max(x,min(1.,(3-j)*v["p"]));v["holm"]=x
    for name,t in (("scores",rows),("tests",tests),("parents",records),("ledger",ledger),("references",diag),("high",alarm)):
        if t:export(out/(name+".csv"),t)
    result(dict(n=len(y),methods=len(ALL),logical=int(np.prod(y.shape[:-1])),severe=len(alarm),parents=len(records)))
if __name__=="__main__":
    rows=[get(r,i)for r,i in POP]
    report({k:np.stack([v[k]for v in rows])for k in rows[0]},Path(os.environ["MX_OUT"]))
