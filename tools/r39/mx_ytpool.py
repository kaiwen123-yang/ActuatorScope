"""A retrospective common-method panel. Preserve every registered result and every denominator."""
from mx_flow import DIR,TOP,verify,Task,result
from mx_yhgrade import LABELS as H
from mx_ykexec import LABELS as K
from mx_ylexec import LABELS as L
from mx_yorun import LABELS as O
from mx_yqexec import LABELS as Q
from mx_ylgrade import scorevals,diagnostics,bootstrap
from mx_zkcontrol import tag
from qx_stats import export
from scipy.stats import binomtest
import sys,numpy as np,os,json
from pathlib import Path
BATCH=(446,447,448,451,452)
EXTRA=(443,445)
COMP=(446,447,451,452)
METHODS=("ref_hold","coarse","ref_wa","ref_short","ref_wide")
EVIDENCE={443:("yhexec","closed.npz",H,"yhgrade"),445:("ykexec","scores.npz",K,"ykgrade"),
     446:("ylexec","control.npz",L,"ylgrade"),447:("ylexec","control.npz",L,"ylgrade"),
     448:("yorun","scores.npz",O,"yofinal"),451:("yqexec","scores.npz",Q,"yqgrade"),452:("yqexec","scores.npz",Q,"yqgrade")}
def keys(batches):
    return [(b*10000+q,i)for b in batches for q in (31,32)for i in range(72)]
def paths(b,r,i):
    key=tag(r,i);g,p,L,grade=EVIDENCE[b]
    sources=[DIR/g/key/"done.json"]
    if b==443:sources.append(DIR/"yhbench"/key/"done.json")
    return tuple(sources)
def one(r,i):
    b=r//10000;g,p,L,grade=EVIDENCE[b]
    key=tag(r,i)
    with np.load(verify(DIR/g/key)/p)as f:y=f["y"]
    if b==443:
        with np.load(verify(DIR/"yhbench"/key)/"base.npz")as f:y=np.concatenate((f["y"],y),2)
    assert y.shape==(3,4,len(L),40) and len(L)==len(set(L))
    assert y.shape[-1]==40 and tuple(L)[:5]==("ref_hold","ref_wide","ref_short","ref_fraction","ref_wa")
    return {k:y[:,:,L.index(k)]for k in (*METHODS,*(("no_model",)if b in COMP else ()))}
def panels(people):
    I=np.arange(len(people));yield "all",I
    for label,s in (("new_family",I%4>=2),("fit_family",I%4<2)):yield label,I[s]
    for j,k in enumerate(("memory","rate","play","reversal")):yield k,I[I%4==j]
    for j in range(0,len(people),144):yield "batch"+str(people[j][0]//10000),I[j:j+144]
    for j in range(0,len(people),72):yield str(people[j][0]),I[j:j+72]
def check(panels0,y,k,ids):
    # Verify the underlying event metric before pooling, directly against each original registered table.
    import csv
    path=TOP/"experiments"/"r39"
    for b in panels0:
        graph=EVIDENCE[b][3]
        f="test_control.csv"if b==443 else "scores.csv"
        with open(verify(DIR/graph/"summary")/f)as t:rows=list(csv.DictReader(t))
        for root in (b*10000+31,b*10000+32):
            select=[v for v in rows if v["group"]==str(root)and v["method"]==k]
            assert len(select)==1,(b,root,k)
            pos=[i for i,p in enumerate(ids)if p[0]==root]
            assert len(pos)==72
            for name in ("task","joint","large","over5"):
                assert sum(y[name][pos])==int(select[0][name]),(b,k,name)
def group(panels0,data,which,methods,rows,pairs,counts):
    people=keys(panels0);y=np.stack([np.stack([data[p][k]for k in methods],2)for p in people])
    s=scorevals(y,y[:,:,:,:1]);ns=len(people)
    assert s["joint"].shape==(ns,len(methods))
    for j,k in enumerate(methods):
        if not j:continue
        check(panels0,{a:v[:,j]for a,v in s.items()},k,people)
    names=[];diff=[]
    for k in methods[2:]:
        j=methods.index(k)
        for field in ("task","joint","large","over5","slide_N","full_N","min_slide_N"):
            v=s[field].astype(float)
            names.append((k,field));diff.append(v[:,1]-v[:,j])
    D=np.stack(diff,1)
    for z,(label,I)in enumerate(panels(people)):
        n=len(I)
        for j,k in enumerate(methods):
            if not j:continue
            rows.append(dict(panel=which,group=label,method=k,n=n,**{a:int(v[I,j].sum())if v.dtype==bool else v[I,j].mean()for a,v in s.items()}))
        q=bootstrap(D,I,67851+z)
        for j,(k,f)in enumerate(names):
            a=D[I,j];m=int((a>1.e-10).sum());l=int((a< -1.e-10).sum())
            p=binomtest(m,m+l).pvalue if m+l else 1.
            pairs.append(dict(panel=which,group=label,method=methods[1],reference=k,metric=f,n=n,
              delta=float(a.mean()),low=q[0,j],high=q[1,j],higher=m,lower=l,p=p if f in ("joint","task","large","over5")else ""))
    for i,(r,j)in enumerate(people):
        for h,k in enumerate(methods[1:],1):
            counts.append(dict(panel=which,root=r,i=j,method=k,task=int(s["task"][i,h]),joint=int(s["joint"][i,h]),
               large=int(s["large"][i,h]),over5=int(s["over5"][i,h]),slide_mN=1000.*s["slide_N"][i,h]))
def plan():
    f=("mx_ytpool.py","mx_yhgrade.py","mx_ykexec.py","mx_ylexec.py","mx_yorun.py","mx_yqexec.py",
       "mx_ylgrade.py","mx_qxscore.py","qx_stats.py","dx_contactctl.py",TOP/"experiments/r39/yt_scope.md")
    f+=tuple(p for r,i in keys((*BATCH,*EXTRA))for p in paths(r//10000,r,i))
    f+=tuple(DIR/g/"summary/done.json"for g in set(a[3]for a in EVIDENCE.values()))
    return {"summary":Task("mx_ytpool.py",files=f)}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);p=keys((*BATCH,*EXTRA));assert len(p)==len(set(p))==1008
    data={i:one(*i)for i in p}
    rows=[];pairs=[];counts=[]
    for s,k in ((BATCH,"aligned"),((443,),"explored"),((445,),"own_prefix")):
        group(s,data,k,METHODS,rows,pairs,counts)
    group(COMP,data,"module",("ref_hold","coarse","no_model"),rows,pairs,counts)
    for k,q in (("controls",rows),("comparisons",pairs),("parents",counts)):export(out/(k+".csv"),q)
    result(dict(n=len(p),primary=len(keys(BATCH)),module=len(keys(COMP)),roots=len(p)//72,comparisons=len(pairs),direct=4))
