"""Equal-volume comparison and training-only thresholds, diagnostics on already executed trajectories."""
from mx_uqfit import *
from mx_ueexec import ALL as ALL475,NAMES,asset,POP as CASES
from dx_contactctl import joint_contact
def plan():
    f=SOURCE+("mx_uqtest.py","mx_ueexec.py","dx_contactctl.py",DIR/"uqfit/summary/done.json",DIR/"ueexec/summary/done.json",
       *(DIR/"uqfit"/key(*t)/"done.json"for t in jobs()),*sorted(files(range(144))),
       *(asset(g,r,i)for r,i in CASES for g in ("ueplan","ueexec")))
    return {"summary":Task("mx_uqtest.py",files=f)}
def volume(panel,x,d,b,t,parents,rows):
    assert x.shape==d.shape==b.shape==t.shape and x.shape[1]==24
    event=(t>1.e-7).any(1);high=(t>.05*b+1.e-7).any(1)
    curves={}
    for k in LABELS:
        s=risk(k,x,d);assert np.isfinite(s).all()
        curves[k]=s
        order=np.lexsort((np.random.default_rng(73578).random(len(s)),s))
        for frac in (.1,.25,.5,.75,1.):
            idx=order[:int(len(s)*frac)]
            rows.append(dict(panel=panel,method=k,fraction=frac,eligible=len(s),n=len(idx),parents=len(set(parents[idx])),
                       raised=int(event[idx].sum()),high=int(high[idx].sum()),rate=float(high[idx].mean())))
    return curves
def main(out):
    setup(73576)
    tr=mixed([j for j in range(144)if j%4<2]);val=mixed([j for j in range(144)if j%4>=2])
    x,d,b,t=samples(tr);idx=tr["role"]==1
    cut={k:np.quantile(risk(k,x[idx],d[idx]),.25)for k in LABELS}
    curves=[];scores=[];old=[];pred=[];truth=[];first=[];control=[];passed=[]
    for name,num in (("461_selected",1),("461_denied",2)):
        ix=val["role"]==num
        volume(name,*[z[ix]for z in samples(val)],val["subject"][ix],curves)
    for r,i in CASES:
        with np.load(verify(asset("ueplan",r,i).parent)/"plan.npz")as p,np.load(verify(asset("ueexec",r,i).parent)/"real.npz")as q:
            old.append(p["old"][:,6:]);pred.append(p["estimated"][:,:,6:]);truth.append(q["suffix"][:,:,6:])
            first.append(p["role"]);control.append(q["y"])
    A=np.stack(first);B=np.stack(old);Y=np.stack(control);P=np.stack(pred);T=np.stack(truth)
    for label in ("rolling","dual"):
        j=NAMES.index(label);use=A[:,:,j]!=0
        p,h=np.where(use)
        S=volume("475_"+label,B[use],(P[:,:,j]-B)[use],T[:,:,0][use],(T[:,:,j]-T[:,:,0])[use],p,curves)
        for method in ("continue","always",*LABELS):
            z=np.zeros_like(use)
            if method=="always":z=use.copy()
            elif method in LABELS:z[use]=S[method]<=cut[method]
            hit=np.where(z[...,None],Y[:,:,ALL475.index(label)],Y[:,:,ALL475.index("late")])
            raw=Y[:,:,0];v=joint_contact(hit,raw)
            event=((T[:,:,j]-T[:,:,0])>1.e-7+.05*T[:,:,0]).any(-1)
            scores.append(dict(candidate=label,method=method,n=len(z),threshold=cut.get(method,""),active=int(z.sum()),
                 accepted_high=int((event&z).sum()),task=int(v["task"].all(1).sum()),joint=int(v["joint"].all(1).sum()),
                 high=int(v["over5"].any(1).sum()),slide_mN=1000.*(raw[:,:,1]-hit[:,:,1]).mean()))
            passed.append(z)
    export(out/"rates.csv",curves);export(out/"gates.csv",scores)
    np.savez(out/"audit.npz",gate=passed)
    result(dict(groups=len(CASES),examples=int(idx.sum()),curves=len(curves),policies=len(scores)))
if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
