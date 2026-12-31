"""Retrospective common-controller audit across four disjoint suites.
No new tuning, training, simulated trial or enlargement by repeated observations."""
import numpy as np,json,csv,os
from pathlib import Path
from mx_flow import DIR,Task,verify,result
from mx_zxtrial import TAGS,tag
from mx_zetrial import ARMS
from mx_zhtrial import NAMES as RANK
from mx_zjswitch import NAMES as COMBINE
from mx_qxscore import scorevals
from qx_stats import export
from dx_contactctl import joint_contact
SOURCES=(
 ("zxtrial",414,"act","values","new",TAGS,"ABC"),
 ("zetrial",416,"act","test","field",ARMS,"reduced"),
 ("zhtrial",417,"run","test","decision",RANK,"reduced"),
 ("zjswitch",418,"test","actual","switch",COMBINE,"reduced"))
NAMES=("hold","nr","wide","abc60")
def records(r):
    return [(r*10000+u,i)for u in (31,32)for i in range(72)]
def shape(v):
    return {q:t.astype(float)for q,t in scorevals(v,v[:,:,:,:1]).items()}
def collect():
    motions=[];groups=[];checks=0
    for g,num,pre,file,key,arms,t in SOURCES:
        m=verify(DIR/g/"summary")
        d=json.loads((m/"result.json").read_text())
        if g=="zxtrial":assert d["triggers"][-1]==0
        elif g=="zetrial":assert d["pulses"]==0
        elif g=="zhtrial":assert d["taps"]==0
        else:assert d["prepared"]==0
        selection=[arms.index(k)for k in ("hold","nr","wide",t)]
        values=[]
        for r,i in records(num):
            p=verify(DIR/g/(pre+tag(r,i)))
            values.append(np.load(p/(file+".npz"))["y"][:,:,selection])
            groups.append((r,i))
        values=np.stack(values);v=shape(values)
        assert values.shape==(144,3,4,4,40)
        rows=list(csv.DictReader(open(m/(key+"_control.csv"))))
        for j,idx in enumerate(selection):
            x=next(z for z in rows if z["group"]=="all"and z["method"]==arms[idx])
            for field in ("task","joint","large","over5"):
                assert int(x[field])==int(v[field][:,j].sum());checks+=1
            for field in ("full_N","slide_N"):
                assert abs(float(x[field])-v[field][:,j].mean())<1.e-10;checks+=1
        motions.append(values)
    assert len(set(groups))==len(groups)==576
    return np.concatenate(motions),np.asarray(groups),checks
def aggregate(out):
    y,idx,checked=collect()
    v=shape(y);s=joint_contact(y,y[:,:,:,:1])
    rows=[];pairs=[];loss=[]
    groups={"all":np.ones(len(y),bool),"known":idx[:,1]%4<2,"novel":idx[:,1]%4>=2}
    for j,name in enumerate(("memory","rate","play","reversal")):groups[name]=idx[:,1]%4==j
    for r in np.unique(idx[:,0]):groups[str(r)]=idx[:,0]==r
    rng=np.random.default_rng(58821)
    for group,mask in groups.items():
        ix=np.flatnonzero(mask)
        for j,k in enumerate(NAMES[1:],1):
            h=s["joint"][ix,:,:,j]
            rows.append(dict(group=group,method=k,n=len(ix),first=int(h[:,0,0].sum()),four=int(h[:,0].all(1).sum()),
             **{f:int(v[f][ix,j].sum())for f in ("task","joint","large","over5","both_gain","effort")},
             full_N=v["full_N"][ix,j].mean(),slide_N=v["slide_N"][ix,j].mean(),
             median_N=np.median(v["slide_N"][ix,j]),improved=int((v["slide_N"][ix,j]>1.e-7).sum())))
            good=v["task"][ix,j].astype(bool)
            duty=y[ix,:,:,j,16:]-y[ix,:,:,0,16:]
            bad=(duty>1.e-7).any((1,2))
            for h in range(24):
                hit=bad[:,h]&good
                loss.append(dict(group=group,method=k,kind=("Irms","Trms","Ipeak","Tpeak")[h//6],axis=h%6+1,n=len(ix),
                     tasks=int(good.sum()),any=int(bad[:,h].sum()),fail=int(hit.sum()),sole=int((hit&(bad.sum(1)==1)).sum())))
        if group not in ("all","known","novel"):continue
        bins=[np.flatnonzero(mask&(idx[:,0]==r))for r in np.unique(idx[:,0])]
        order=np.concatenate(bins);assert np.array_equal(order,ix)
        w=np.hstack([rng.multinomial(len(b),np.full(len(b),1./len(b)),size=16000)for b in bins])/len(ix)
        for j in (1,2):
            keys=("task","joint","large","over5","full_N","slide_N")
            D=np.stack([v[k][ix,3]-v[k][ix,j]for k in keys],1);lo,hi=np.quantile(w@D,[.025,.975],0)
            for h,f in enumerate(keys):
                pairs.append(dict(group=group,ref=NAMES[j],metric=f,n=len(ix),mean=D[:,h].mean(),low=lo[h],high=hi[h],
                    positive=int((D[:,h]>1.e-10).sum()),negative=int((D[:,h]<-1.e-10).sum())))
    export(out/"shared.csv",rows);export(out/"paired.csv",pairs);export(out/"loss.csv",loss)
    result(dict(n=len(y),roots=np.unique(idx[:,0]).tolist(),table_checks=checked,draws=16000,retrospective=True))
def plan():
    f=["mx_zxtrial.py","mx_zetrial.py","mx_zhtrial.py","mx_zjswitch.py","mx_qxscore.py","qx_stats.py","dx_contactctl.py"]
    for g,n,p,*rest in SOURCES:
        f.append(DIR/g/"summary/done.json")
        f.extend(DIR/g/(p+tag(r,i))/"done.json"for r,i in records(n))
    return {"summary":Task("mx_zjpool.py",files=tuple(f))}
if __name__=="__main__":aggregate(Path(os.environ["MX_OUT"]))
